#!/usr/bin/env python3
"""
Stage 2 — plan the camera path.

Turns the interpolated instructor aim path into one crop rectangle per output
frame, using a "virtual camera operator" model:

  1. pre-smooth the raw aim (zero-lag centered average — offline advantage)
  2. DEADZONE: the crop holds still while the aim stays within a margin of the
     current center; only when the aim leaves the margin does the camera pan,
     and only enough to bring the aim back to the margin edge
  3. SPEED CLAMP: limit px/frame so pans ease instead of snapping

Fixed crop size (default 1280x720). Output: camerapath JSON = dense list of
[x,y,w,h] crops, ready for stage 3 to render.

Example:
    python stage2_plan.py data/pose_v2_22-32.json -o data/camerapath_v2_22-32.json
"""
import argparse
import json
import math
import os

import numpy as np

from plot_target import interpolated_target


def centered_smooth(a, window):
    """Zero-lag moving average that ignores NaNs (offline, so no phase lag)."""
    if window <= 1:
        return a.copy()
    mask = ~np.isnan(a)
    filled = np.where(mask, a, 0.0)
    k = np.ones(window)
    num = np.convolve(filled, k, mode="same")
    den = np.convolve(mask.astype(float), k, mode="same")
    out = np.divide(num, den, out=np.full_like(a, np.nan), where=den > 0)
    return out


def suppress_transients(target, band, max_frames):
    """Look-ahead hold-through: flatten brief excursions that LEAVE the hold
    band and RETURN to it within max_frames — a live camera must chase these,
    but offline we can see they reverse, so we hold (like a human operator who
    ignores a presenter stepping aside for a moment). Sustained moves (departure
    that persists past max_frames) and permanent relocations are kept."""
    if max_frames <= 0:
        return target
    n = len(target)
    out = np.array(target, dtype=float)
    finite = np.where(~np.isnan(target))[0]
    if len(finite) == 0:
        return out
    baseline = target[finite[0]]
    i = 0
    while i < n:
        t = target[i]
        if np.isnan(t):
            out[i] = baseline
            i += 1
        elif abs(t - baseline) <= band:
            baseline = t                       # inside band -> track slow drift
            out[i] = t
            i += 1
        else:
            j = i                              # scan the excursion until it returns
            while j < n and (np.isnan(target[j]) or abs(target[j] - baseline) > band):
                j += 1
            if j < n and (j - i) <= max_frames:
                out[i:j] = baseline            # transient round-trip -> hold
            else:
                for k in range(i, j):          # sustained/permanent -> keep, re-baseline
                    if not np.isnan(target[k]):
                        out[k] = target[k]
                        baseline = target[k]
            i = j
    return out


def plan_axis(target, center_min, center_max, deadzone, settle, max_speed,
              max_accel, start):
    """Hysteresis follow with re-centering + SYMMETRIC acceleration limiting.

    Two thresholds: hold until the subject leaves the DEADZONE (outer trigger);
    once moving, aim to CENTER the subject and keep going until within SETTLE of
    center (inner release) — 'commit to the move', no edge-chatter.

    Motion is an acceleration-limited (trapezoidal) profile: velocity may change
    by at most `max_accel` per frame in EITHER direction, so the pan ramps up
    from rest exactly as gently as it ramps down to a stop (symmetric ease-in /
    ease-out). A stopping-distance velocity cap (v <= sqrt(2*a*error)) guarantees
    it decelerates in time with no overshoot. Returns crop-center array."""
    n = len(target)
    center = np.empty(n)
    c = start
    v = 0.0
    moving = False
    for i in range(n):
        t = target[i]
        if np.isnan(t):
            goal = c                       # no target -> hold
        else:
            err = t - c
            if not moving and abs(err) > deadzone:
                moving = True              # left the deadzone -> engage
            if moving:
                goal = t                   # aim to CENTER the subject
                if abs(err) <= settle:
                    moving = False         # centered -> release, hold
                    goal = c
            else:
                goal = c                   # holding inside deadzone

        error = goal - c
        if abs(error) < 1e-6:
            v_cap = 0.0
        else:                              # fastest speed from which we can still stop in `error`
            v_stop = math.sqrt(2.0 * max_accel * abs(error))
            v_cap = math.copysign(min(max_speed, v_stop), error)
        v = min(max(v_cap, v - max_accel), v + max_accel)   # symmetric accel clamp
        c += v
        c = min(max(c, center_min), center_max)   # keep crop inside the frame
        center[i] = c
    return center


def main():
    ap = argparse.ArgumentParser(description="Stage 2: plan the camera crop path")
    ap.add_argument("pose_json")
    ap.add_argument("-o", "--output", default="data/camerapath.json")
    ap.add_argument("--crop-w", type=int, default=1280)
    ap.add_argument("--crop-h", type=int, default=720)
    # "locked-off" defaults: large deadzone, gentle pan
    ap.add_argument("--deadzone-x", type=float, default=200.0, help="px from center before panning")
    ap.add_argument("--deadzone-y", type=float, default=80.0)
    ap.add_argument("--settle-frac", type=float, default=0.12,
                    help="once moving, pan until subject is within this fraction of the "
                         "deadzone from center (smaller = centers more tightly)")
    ap.add_argument("--max-speed-x", type=float, default=8.0, help="px/frame max pan")
    ap.add_argument("--max-speed-y", type=float, default=4.0)
    ap.add_argument("--smooth-time", type=float, default=0.4,
                    help="ease time (s) for the critically-damped pan (bigger = softer)")
    ap.add_argument("--presmooth", type=int, default=15, help="jitter pre-smooth window (frames)")
    ap.add_argument("--suppress-transients", type=float, default=4.0,
                    help="hold through excursions that return within this many seconds (0=off)")
    ap.add_argument("--lookahead", type=float, default=0.3,
                    help="aim at where the subject will be this many seconds ahead "
                         "(offline anticipation: starts pans early + adds lead room; 0=off)")
    ap.add_argument("--max-bridge", type=int, default=20, help="max gap to interpolate the aim")
    args = ap.parse_args()

    d = json.load(open(args.pose_json))
    fps = d["video"]["fps"]
    W, H = d["video"]["width"], d["video"]["height"]
    cw, ch = args.crop_w, args.crop_h
    if cw > W or ch > H:
        raise SystemExit(f"crop {cw}x{ch} larger than source {W}x{H}")

    frames, tx, ty = interpolated_target(d, max_bridge=args.max_bridge)
    st_frames = int(round(args.suppress_transients * fps))
    tx = suppress_transients(tx, args.deadzone_x, st_frames)
    ty = suppress_transients(ty, args.deadzone_y, st_frames)
    tx = centered_smooth(tx, args.presmooth)
    ty = centered_smooth(ty, args.presmooth)

    # LOOK-AHEAD: aim at the future target so pans start early (offline anticipation).
    lead = int(round(args.lookahead * fps))
    if lead > 0:
        idx = np.clip(np.arange(len(tx)) + lead, 0, len(tx) - 1)
        tx = tx[idx]
        ty = ty[idx]

    cxmin, cxmax = cw / 2, W - cw / 2
    cymin, cymax = ch / 2, H - ch / 2
    # start centered on the first known aim (clamped), else frame center
    first = next((v for v in tx if not np.isnan(v)), W / 2)
    firsty = next((v for v in ty if not np.isnan(v)), H / 2)
    # accel limit derived from smooth_time = time (s) to ramp from 0 to max_speed.
    # smaller smooth_time -> higher max_accel (snappier); symmetric on start & stop.
    ramp_frames = max(1.0, args.smooth_time * fps)
    accel_x = args.max_speed_x / ramp_frames
    accel_y = args.max_speed_y / ramp_frames
    cx = plan_axis(tx, cxmin, cxmax, args.deadzone_x, args.settle_frac * args.deadzone_x,
                   args.max_speed_x, accel_x, min(max(first, cxmin), cxmax))
    cy = plan_axis(ty, cymin, cymax, args.deadzone_y, args.settle_frac * args.deadzone_y,
                   args.max_speed_y, accel_y, min(max(firsty, cymin), cymax))

    crops = []
    for i, f in enumerate(frames):
        x = int(round(cx[i] - cw / 2))
        y = int(round(cy[i] - ch / 2))
        x = min(max(x, 0), W - cw)
        y = min(max(y, 0), H - ch)
        crops.append({"frame": int(f), "crop": [x, y, cw, ch]})

    # how much did the camera actually move? (motion budget report)
    dxy = np.abs(np.diff(cx)) + np.abs(np.diff(cy))
    moving = int(np.count_nonzero(dxy > 0.5))
    out = {
        "output": {"width": cw, "height": ch, "aspect": f"{cw}:{ch}"},
        "source": {"width": W, "height": H, "fps": fps,
                   "path": d["video"]["path"]},
        "params": {"crop_w": cw, "crop_h": ch,
                   "deadzone_x": args.deadzone_x, "deadzone_y": args.deadzone_y,
                   "settle_frac": args.settle_frac,
                   "max_speed_x": args.max_speed_x, "max_speed_y": args.max_speed_y,
                   "smooth_time": args.smooth_time,
                   "suppress_transients": args.suppress_transients,
                   "lookahead": args.lookahead,
                   "presmooth": args.presmooth, "max_bridge": args.max_bridge,
                   "start_frame": int(frames[0]), "end_frame": int(frames[-1]) + 1},
        "summary": {"frames": len(frames),
                    "moving_frames": moving,
                    "moving_pct": round(100.0 * moving / max(len(frames) - 1, 1), 1),
                    "pan_x_range": [int(cx.min()), int(cx.max())]},
        "frames": crops,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    json.dump(out, open(args.output, "w"))
    print(f"[stage2] {len(frames)} frames, camera moving {out['summary']['moving_pct']}% "
          f"of the time, pan-x range {out['summary']['pan_x_range']}")
    print(f"[stage2] wrote {args.output}")


if __name__ == "__main__":
    main()
