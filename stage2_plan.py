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


def regional_speed(target, window):
    """Per-frame estimate of how fast the SUBJECT is moving in the region ahead.

    For each frame, look forward `window` frames at the subject's own speed and
    take a SPEED-WEIGHTED mean, sum(s^2)/sum(s) — an average that leans toward
    the fast samples. A plain mean would be dragged to ~0 by the long stationary
    stretches (median subject speed is 0.2 px/frame); a raw max would latch onto
    single-frame detection jitter. This sits between: robust like an average,
    but pulled up by the peak of the move, which is the pace the camera has to
    match. Forward-looking is legitimate here — stage 2 is offline."""
    s = np.abs(np.diff(target, prepend=target[0]))
    s = np.nan_to_num(s, nan=0.0)
    # full-mode convolution indexed from window-1 gives FORWARD sums:
    # out[i] = sum(s[i : i+window])  (tail windows are naturally partial)
    k = np.ones(window)
    num = np.convolve(s * s, k, mode="full")[window - 1:]
    den = np.convolve(s, k, mode="full")[window - 1:]
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)


def lead_indices(speed, lead_distance, min_frames, max_frames):
    """Per-frame look-ahead that holds the lead DISTANCE constant.

    A fixed look-ahead TIME leads the subject by speed*time, so it over-leads
    exactly when he is moving fastest — the moment with the least margin to
    spare, which is what makes a fixed lookahead fall off a cliff (see the
    56420-56570 sprint). Inverting it, lead_frames = distance / speed, gives a
    short lead on a sprint and a long one on a slow drift: the anticipation is
    large when it is safe and self-limits when it is not."""
    lead = lead_distance / np.maximum(speed, 1e-3)
    return np.clip(lead, min_frames, max_frames).astype(int)


def auto_lookahead(d, frames, tx0, cw, solve, args, fps):
    """Search the lead parameter in code instead of by hand.

    Scores each candidate on the two things the hand sweep traded off:
      CENTERING  mean |subject - crop center|   (lower is better -> the objective)
      SAFETY     min head-box margin inside the crop  (a hard constraint)
    Centering improves monotonically with lead right up until the camera starts
    over-leading and the subject falls out of the BACK of the frame, so optimising
    centering alone would happily walk off that cliff — hence the margin floor is
    a constraint, not a weighted term. Returns (best_param, cx, cy)."""
    from plot_regions import head_extents
    head_l, head_r = head_extents(d, np.asarray(frames), args.max_bridge)

    if args.adaptive_lookahead:      # lead distance, as a fraction of the deadzone
        candidates = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
    else:                            # lead time in seconds
        candidates = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]

    print(f"[auto] searching {'lead-frac' if args.adaptive_lookahead else 'lookahead'} "
          f"over {len(candidates)} candidates (margin floor {args.min_margin:g}px)")
    results = []
    for p in candidates:
        cx, cy, caps = solve(p)
        cam_l = cx - cw / 2.0
        margin = np.nanmin(np.minimum(head_l - cam_l, cam_l + cw - head_r))
        off = np.abs(tx0 - cx)
        centering = float(np.nanmean(off))
        ok = margin >= args.min_margin
        results.append((p, centering, margin, ok, cx, cy, caps))
        print(f"[auto]   {p:5.2f} -> centering {centering:6.1f}px  margin {margin:6.1f}px"
              f"  {'ok' if ok else 'REJECT (margin)'}")

    feasible = [r for r in results if r[3]]
    if not feasible:
        best = max(results, key=lambda r: r[2])     # nothing passes -> safest
        print(f"[auto] WARNING: no candidate held {args.min_margin:g}px; "
              f"falling back to the safest ({best[0]:.2f}, margin {best[2]:.0f}px)")
    else:
        best = min(feasible, key=lambda r: r[1])    # best centered among the safe
    print(f"[auto] chose {best[0]:.2f} -> centering {best[1]:.1f}px, margin {best[2]:.0f}px")
    return best[0], best[4], best[5], best[6]


def plan_axis(target, center_min, center_max, deadzone, settle, caps,
              ramp_frames, start):
    """Hysteresis follow with re-centering + SYMMETRIC acceleration limiting.

    Two thresholds: hold until the subject leaves the DEADZONE (outer trigger);
    once moving, aim to CENTER the subject and keep going until within SETTLE of
    center (inner release) — 'commit to the move', no edge-chatter.

    Motion is an acceleration-limited (trapezoidal) profile: velocity may change
    by at most `max_accel` per frame in EITHER direction, so the pan ramps up
    from rest exactly as gently as it ramps down to a stop (symmetric ease-in /
    ease-out). A stopping-distance velocity cap (v <= sqrt(2*a*error)) guarantees
    it decelerates in time with no overshoot.

    `caps` is a PER-FRAME speed ceiling (px/frame). The value is sampled once, at
    pan ONSET, and frozen for the whole pan — a mid-pan change would break the
    symmetry of the trapezoid and invalidate the stopping-distance guarantee.
    Acceleration is derived from it as cap/ramp_frames, so `smooth_time` stays
    the invariant: a faster pan ramps harder but takes the SAME time to reach
    cruise. Returns crop-center array."""
    n = len(target)
    center = np.empty(n)
    c = start
    v = 0.0
    moving = False
    max_speed = float(caps[0])
    max_accel = max_speed / ramp_frames
    for i in range(n):
        t = target[i]
        if np.isnan(t):
            goal = c                       # no target -> hold
        else:
            err = t - c
            if not moving and abs(err) > deadzone:
                moving = True              # left the deadzone -> engage
                max_speed = float(caps[i])          # freeze the pace for this pan
                max_accel = max_speed / ramp_frames
            if moving:
                goal = t                   # aim to CENTER the subject
                if abs(err) <= settle:
                    moving = False         # centered -> release, hold
                    goal = c
            else:
                goal = c                   # holding inside deadzone

        # NEVER aim where the crop cannot go. The subject can stand outside the
        # reachable range (he reaches cx~300; a 640 crop bottoms out at 320), and
        # aiming there means arriving at the frame edge at full speed only to be
        # truncated by the position clamp below — a hard stop that bypasses the
        # accel limit (peak |a| 1.39 vs the 0.19 limit, at frame ~41900).
        # Clamping the GOAL instead turns the wall into an ordinary target: error
        # shrinks to zero on approach, so the existing stopping-distance cap eases
        # the camera into the edge under the same accel limit as any other stop.
        goal = min(max(goal, center_min), center_max)

        error = goal - c
        if abs(error) < 1e-6:
            v_cap = 0.0
        else:
            # Fastest speed from which we can still stop within `error`, in DISCRETE
            # frames. The continuous form sqrt(2*a*e) is self-consistent only for
            # infinitesimal steps: taking a whole frame before re-evaluating drifts
            # the velocity above the curve, and once above it the accel limit cannot
            # recover — the camera then arrives hot and gets truncated. Summing the
            # actual ramp v + (v-a) + ... + 0 = (v^2 + a*v)/(2a) and solving for v
            # gives the exact discrete bound, so stops land on the goal.
            a = max_accel
            v_stop = (-a + math.sqrt(a * a + 8.0 * a * abs(error))) / 2.0
            v_cap = math.copysign(min(max_speed, v_stop), error)
        v = min(max(v_cap, v - max_accel), v + max_accel)   # symmetric accel clamp
        # Never step PAST the goal. sqrt(2*a*err) is exact in continuous time, but
        # in discrete frames the last step can carry further than the remaining
        # error, and the accel limit cannot bleed the speed off fast enough to
        # prevent it. Landing exactly on the goal costs a sub-pixel deceleration
        # instead of the hard truncation the position clamp would apply.
        if error > 0:
            v = min(v, error)
        elif error < 0:
            v = max(v, error)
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
    ap.add_argument("--max-speed-x", type=float, default=8.0,
                    help="px/frame max pan (with --adaptive-speed this is the CEILING)")
    ap.add_argument("--max-speed-y", type=float, default=4.0)
    ap.add_argument("--adaptive-speed", action="store_true",
                    help="derive each pan's speed cap from how fast the SUBJECT is "
                         "moving in that region, instead of one fixed cap")
    ap.add_argument("--speed-gain", type=float, default=1.5,
                    help="adaptive: cap = gain * regional subject speed. Must exceed 1 "
                         "or the camera can never close the deadzone gap on a moving "
                         "subject (it would only match his pace, never catch up)")
    ap.add_argument("--speed-window", type=float, default=2.0,
                    help="adaptive: seconds of subject motion ahead to average over")
    ap.add_argument("--min-speed-frac", type=float, default=0.25,
                    help="adaptive: floor on the cap, as a fraction of max-speed "
                         "(keeps slow drifts from taking forever)")
    ap.add_argument("--smooth-time", type=float, default=0.4,
                    help="ease time (s) for the critically-damped pan (bigger = softer)")
    ap.add_argument("--presmooth", type=int, default=15, help="jitter pre-smooth window (frames)")
    ap.add_argument("--suppress-transients", type=float, default=4.0,
                    help="hold through excursions that return within this many seconds (0=off)")
    ap.add_argument("--lookahead", type=float, default=0.3,
                    help="aim at where the subject will be this many seconds ahead "
                         "(offline anticipation: starts pans early + adds lead room; 0=off)")
    ap.add_argument("--adaptive-lookahead", action="store_true",
                    help="derive the lead per-frame from subject speed, holding the "
                         "lead DISTANCE constant instead of the lead TIME — a fixed "
                         "lead time over-leads exactly when the subject is fastest")
    ap.add_argument("--lead-frac", type=float, default=0.6,
                    help="adaptive-lookahead: target lead distance as a fraction of "
                         "the deadzone (this is what --auto-lookahead searches)")
    ap.add_argument("--min-lookahead", type=float, default=0.2,
                    help="adaptive-lookahead: lower bound on the derived lead (s)")
    ap.add_argument("--max-lookahead", type=float, default=3.0,
                    help="adaptive-lookahead: upper bound on the derived lead (s)")
    ap.add_argument("--auto-lookahead", action="store_true",
                    help="search the lead parameter in code: plan a path for each "
                         "candidate, keep the best-centred one that still holds "
                         "--min-margin px of head margin. Searches --lead-frac when "
                         "--adaptive-lookahead is on, else --lookahead seconds")
    ap.add_argument("--min-margin", type=float, default=90.0,
                    help="auto-lookahead: reject candidates whose min head margin "
                         "falls below this (px). 90 is the playbook safe floor")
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

    tx0, ty0 = tx.copy(), ty.copy()          # UNSHIFTED aim = where he actually is
    cxmin, cxmax = cw / 2, W - cw / 2
    cymin, cymax = ch / 2, H - ch / 2
    # accel limit derived from smooth_time = time (s) to ramp from 0 to the cap.
    # smaller smooth_time -> higher accel (snappier); symmetric on start & stop.
    ramp_frames = max(1.0, args.smooth_time * fps)
    sw = max(2, int(round(args.speed_window * fps)))
    n = len(tx0)

    def solve(lead_param):
        """Plan both axes for one value of the lead parameter (seconds when the
        lead is a fixed time, else lead-distance fraction of the deadzone)."""
        # LOOK-AHEAD: aim at the FUTURE target so pans start early. The speed the
        # cap is derived from is sampled at the SAME shifted index, so the pace
        # matches the region actually being aimed at.
        sx = regional_speed(tx0, sw)
        sy = regional_speed(ty0, sw)
        ar = np.arange(n)
        if args.adaptive_lookahead:
            lx = lead_indices(sx, lead_param * args.deadzone_x,
                              args.min_lookahead * fps, args.max_lookahead * fps)
            ly = lead_indices(sy, lead_param * args.deadzone_y,
                              args.min_lookahead * fps, args.max_lookahead * fps)
            ix = np.clip(ar + lx, 0, n - 1)
            iy = np.clip(ar + ly, 0, n - 1)
        else:
            lead = int(round(lead_param * fps))
            ix = iy = np.clip(ar + lead, 0, n - 1)
        tx, ty = tx0[ix], ty0[iy]
        sx, sy = sx[ix], sy[iy]

        # SPEED CAP: either one fixed ceiling, or (adaptive) a cap that tracks how
        # fast the subject himself is moving in each region — a camera operator pans
        # at the pace of the thing he is following, not at some absolute rate.
        if args.adaptive_speed:
            caps_x = np.clip(args.speed_gain * sx,
                             args.min_speed_frac * args.max_speed_x, args.max_speed_x)
            caps_y = np.clip(args.speed_gain * sy,
                             args.min_speed_frac * args.max_speed_y, args.max_speed_y)
        else:
            caps_x = np.full(n, args.max_speed_x)
            caps_y = np.full(n, args.max_speed_y)

        first = next((v for v in tx if not np.isnan(v)), W / 2)
        firsty = next((v for v in ty if not np.isnan(v)), H / 2)
        cx = plan_axis(tx, cxmin, cxmax, args.deadzone_x,
                       args.settle_frac * args.deadzone_x, caps_x, ramp_frames,
                       min(max(first, cxmin), cxmax))
        cy = plan_axis(ty, cymin, cymax, args.deadzone_y,
                       args.settle_frac * args.deadzone_y, caps_y, ramp_frames,
                       min(max(firsty, cymin), cymax))
        return cx, cy, caps_x

    lead_param = args.lead_frac if args.adaptive_lookahead else args.lookahead
    if args.auto_lookahead:
        lead_param, cx, cy, caps_x = auto_lookahead(d, frames, tx0, cw, solve, args, fps)
    else:
        cx, cy, caps_x = solve(lead_param)

    # `center` is the true sub-pixel camera position (what the controller solved);
    # `crop` is that position quantized to the integer pixel rect stage 3 renders.
    # Keep both: the float center is the honest motion signal for the velocity /
    # acceleration diagnostics, which otherwise bottom out at the 1px quant floor.
    crops = []
    for i, f in enumerate(frames):
        x = int(round(cx[i] - cw / 2))
        y = int(round(cy[i] - ch / 2))
        x = min(max(x, 0), W - cw)
        y = min(max(y, 0), H - ch)
        crops.append({"frame": int(f), "crop": [x, y, cw, ch],
                      "center": [round(float(cx[i]), 4), round(float(cy[i]), 4)]})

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
                   "adaptive_speed": args.adaptive_speed,
                   "speed_gain": args.speed_gain, "speed_window": args.speed_window,
                   "min_speed_frac": args.min_speed_frac,
                   "smooth_time": args.smooth_time,
                   "suppress_transients": args.suppress_transients,
                   "lookahead": args.lookahead,
                   "adaptive_lookahead": args.adaptive_lookahead,
                   "lead_frac": lead_param if args.adaptive_lookahead else args.lead_frac,
                   "min_lookahead": args.min_lookahead,
                   "max_lookahead": args.max_lookahead,
                   "auto_lookahead": args.auto_lookahead,
                   "lead_param_used": lead_param,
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
    if args.adaptive_speed:
        vx = np.abs(np.diff(cx))
        used = vx[vx > 1e-9]
        print(f"[stage2] adaptive speed (gain {args.speed_gain}, window "
              f"{args.speed_window}s, floor {args.min_speed_frac:g}*max): "
              f"cap ranged {caps_x.min():.2f}-{caps_x.max():.2f} px/frame "
              f"(ceiling {args.max_speed_x}); actual peak |v| {used.max():.2f}")
    print(f"[stage2] wrote {args.output}")


if __name__ == "__main__":
    main()
