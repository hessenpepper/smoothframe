#!/usr/bin/env python3
"""
Stage 2b — turn a segmentation into a camera path by rounding its corners.

stage2_segment.py already produces the camera position, not a target to chase:
hold at c_k, walk to c_{k+1} along the fitted line, hold there. The only thing
wrong with that path is its CORNERS — velocity steps from 0 to the walk slope
instantly at each junction, which is infinite acceleration.

So the whole job here is smoothing those corners, and the clean way to do it is
in the VELOCITY domain. The velocity profile is a square wave: 0 during holds,
the fitted slope during walks. Box-filtering it turns each step into a linear
ramp — which integrates to a parabolic blend on the position curve, i.e. exactly
the linear-segments-with-parabolic-blends trajectory a mechanical camera head
would follow. Acceleration is then bounded by slope/blend_frames everywhere, by
construction rather than by a controller enforcing it.

Two properties fall out for free:
  * a box filter preserves the integral, so every hold center is still hit
    exactly and the path lands where the segmentation said it should;
  * the walk itself stays at the subject's own speed, because that slope came
    from fitting HIS motion — there is no gain or lag term anywhere.

--jerk-limit applies the filter twice (S-curve): acceleration ramps instead of
stepping, at the cost of a slightly longer blend.

Example:
    python stage2_path.py data/segments_640.json -o data/camerapath_seg.json
"""
import argparse
import json
import os

import numpy as np


def box_smooth(v, width):
    """Centered moving average — preserves sum, so the path still lands on target."""
    if width <= 1:
        return v.copy()
    k = np.ones(width) / width
    pad = width          # holds are v=0 at both ends, so zero-padding is exact
    vp = np.concatenate([np.zeros(pad), v, np.zeros(pad)])
    return np.convolve(vp, k, mode="same")[pad:pad + len(v)]


def main():
    ap = argparse.ArgumentParser(description="Stage 2b: segmentation -> camera path")
    ap.add_argument("segments_json")
    ap.add_argument("-o", "--output", default="data/camerapath_seg.json")
    ap.add_argument("--blend-time", type=float, default=1.0,
                    help="seconds to ease from a hold into the walk speed (and back). "
                         "Bounds acceleration at walk_speed/(blend_time*fps)")
    ap.add_argument("--jerk-limit", action="store_true",
                    help="apply the blend twice (S-curve): acceleration ramps in "
                         "instead of stepping in")
    args = ap.parse_args()

    sg = json.load(open(args.segments_json))
    fps = sg["source"]["fps"]
    W, H = sg["source"]["width"], sg["source"]["height"]
    cw, ch = sg["params"]["crop_w"], sg["params"]["crop_h"]
    segs = sg["segments"]
    f0, f1 = sg["params"]["start_frame"], sg["params"]["end_frame"]
    n = f1 - f0

    # Velocity profile: zero while holding, the fitted walk slope while walking.
    # Built for x from the fit; y has no fitted walk, so it ramps linearly over the
    # same window (vertical moves are small enough that the shape barely matters).
    vx = np.zeros(n)
    vy = np.zeros(n)
    fallbacks = 0
    pans = []                        # [start, end, x_from, x_to, y_from, y_to, first, last]
    for k, s in enumerate(segs[:-1]):
        tr = s.get("transit")
        cy0, cy1 = s["center"][1], segs[k + 1]["center"][1]
        cx0, cx1 = s["center"][0], segs[k + 1]["center"][0]
        if tr:
            a, z = tr["pan_start_frame"] - f0, tr["pan_end_frame"] - f0
        else:                       # no clean walk: ramp across the raw boundary
            fallbacks += 1
            mid = s["end_frame"] - f0
            half = max(1, int(round(0.5 * args.blend_time * fps)))
            a, z = mid - half, mid + half
        a, z = max(0, min(a, n - 1)), max(1, min(z, n))
        if z <= a:
            z = a + 1
        pans.append([a, z, cx0, cx1, cy0, cy1, k, k + 1])

    # MERGE OVERLAPPING PAN WINDOWS. When a hold is shorter than the pans on
    # either side of it — which happens once the holds get short enough for the
    # refinement to eat them whole — consecutive windows overlap. Writing them
    # into the velocity profile independently would let the later one OVERWRITE
    # the earlier one's frames, silently discarding that much displacement, and
    # the camera then never arrives at the hold it was aiming for (68px short at
    # frame 43000 on the coverage-100 run). Merging instead keeps one move that
    # runs from the first hold's center to the last one's, so the displacement is
    # whatever the segmentation asked for. The holds bridged over are ABSORBED —
    # the camera passes through them without stopping, which is the honest
    # outcome for a hold too short to stop at.
    merged = []
    for p in pans:
        if merged and p[0] < merged[-1][1]:
            m = merged[-1]
            m[1] = max(m[1], p[1])      # extend the window
            m[3], m[5] = p[3], p[5]     # ...to the LATER pan's destination
            m[7] = p[7]
        else:
            merged.append(list(p))
    absorbed = sum(m[7] - m[6] - 1 for m in merged)

    for a, z, cx0, cx1, cy0, cy1, _, _ in merged:
        vx[a:z] = (cx1 - cx0) / (z - a)     # exact displacement over the window
        vy[a:z] = (cy1 - cy0) / (z - a)

    blend = max(1, int(round(args.blend_time * fps)))
    passes = 2 if args.jerk_limit else 1
    for _ in range(passes):
        vx = box_smooth(vx, blend)
        vy = box_smooth(vy, blend)

    cx = segs[0]["center"][0] + np.cumsum(vx)
    cy = segs[0]["center"][1] + np.cumsum(vy)
    cx = np.clip(cx, cw / 2.0, W - cw / 2.0)
    cy = np.clip(cy, ch / 2.0, H - ch / 2.0)

    frames = np.arange(f0, f1)
    crops = []
    for i, f in enumerate(frames):
        x = int(min(max(round(cx[i] - cw / 2.0), 0), W - cw))
        y = int(min(max(round(cy[i] - ch / 2.0), 0), H - ch))
        crops.append({"frame": int(f), "crop": [x, y, cw, ch],
                      "center": [round(float(cx[i]), 4), round(float(cy[i]), 4)]})

    v = np.diff(cx)
    a = np.diff(v)
    moving = int(np.count_nonzero(np.abs(v) > 1e-6))
    # did the blends leave each hold plateau intact? (they overlap on short holds)
    # Holds absorbed by a merge are excluded — the camera deliberately passes
    # through those without stopping, so measuring them as "error" is misleading.
    absorbed_idx = {i for m in merged for i in range(m[6] + 1, m[7])}
    hold_err = [0.0]
    for k, s in enumerate(segs):
        if k in absorbed_idx:
            continue
        i0, i1 = s["start_frame"] - f0, s["end_frame"] - f0
        mid = (i0 + i1) // 2
        hold_err.append(abs(cx[mid] - s["center"][0]))

    out = {
        "output": {"width": cw, "height": ch, "aspect": f"{cw}:{ch}"},
        "source": {"width": W, "height": H, "fps": fps, "path": sg["source"]["path"]},
        "params": {"crop_w": cw, "crop_h": ch,
                   "blend_time": args.blend_time, "jerk_limit": args.jerk_limit,
                   "coverage": sg["params"]["coverage"],
                   "from_segments": os.path.basename(args.segments_json),
                   "start_frame": f0, "end_frame": f1},
        "summary": {"frames": n, "holds": len(segs), "pans": len(merged),
                    "pans_before_merge": max(len(segs) - 1, 0),
                    "holds_absorbed": int(absorbed),
                    "moving_frames": moving,
                    "moving_pct": round(100.0 * moving / max(n - 1, 1), 1),
                    "peak_velocity": round(float(np.max(np.abs(v))), 3),
                    "peak_accel": round(float(np.max(np.abs(a))), 4),
                    "max_hold_error": round(float(max(hold_err)), 2),
                    "pan_x_range": [int(cx.min()), int(cx.max())]},
        "frames": crops,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    json.dump(out, open(args.output, "w"))
    s = out["summary"]
    print(f"[path] {n} frames, {s['holds']} holds / {s['pans']} pans, "
          f"moving {s['moving_pct']}% of the time")
    if absorbed:
        print(f"[path] merged {s['pans_before_merge'] - s['pans']} overlapping pan "
              f"window(s); {absorbed} hold(s) absorbed (too short to stop at)")
    print(f"[path] peak |v| {s['peak_velocity']} px/frame, "
          f"peak |a| {s['peak_accel']} px/frame^2")
    print(f"[path] worst hold-center error after blending: {s['max_hold_error']}px "
          f"(blends overlap when a hold is shorter than the blend)")
    if fallbacks:
        print(f"[path] {fallbacks} pan(s) had no fitted walk — ramped across the boundary")
    print(f"[path] wrote {args.output}")


if __name__ == "__main__":
    main()
