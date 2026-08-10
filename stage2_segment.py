#!/usr/bin/env python3
"""
Stage 2a — segment the timeline into static-camera HOLDS.

A camera that CHASES the subject — centre him, wait for him to stray, pan —
makes pans it did not need. The first one exists only because the camera started
on his first-frame position, when a centre 126px away would have covered the
next 73 seconds without moving at all.

This stage asks the offline question instead: over the WHOLE timeline, what is
the smallest set of static camera positions that keeps the subject framed? A
segment [i,j) is holdable by one center iff the subject's entire x-range inside
it fits the coverage window, i.e. (max - min) <= 2R. Greedy longest-first is
provably OPTIMAL for minimising the number of such segments — the feasibility
test is prefix-monotone (if [i,j) fits then so does every shorter prefix), so by
the usual exchange argument greedy's k-th boundary is always at least as far
right as any other solution's k-th boundary.

Minimising pan COUNT is only half the job: a segment's feasible centers form a
band [max-R, min+R], and picking the wrong point in that band leaves the subject
sitting off-centre for most of the hold. So the center is chosen by OCCUPANCY —
the time-weighted median of where he actually was — clamped into the band. The
median (not the mean) because it minimises mean |subject - center|, which is the
centering metric we tune against.

Output: a waypoint list (one hold per segment), ready for a trajectory generator
to connect with accel-limited moves. This stage decides WHERE and WHEN to hold;
it does not generate motion.

Example:
    python stage2_segment.py data/pose_v2_22-32.json -o data/segments_c170.json
"""
import argparse
import json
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


def segment_axis(x, R, pan_frames):
    """Greedy longest-feasible-first partition — optimal for minimum segment count.

    A hold runs [i, hold_end); the camera then spends `pan_frames` transiting
    [hold_end, next_i) before the next hold begins. The pan is carved out of the
    END of the hold, not added after it: coverage by this hold fails at frame
    `next_i`, so the move has to be FINISHED by then, which means starting it
    early. Panning only once he has already left is the chasing behaviour this
    stage exists to avoid.

    Carving the pan out also buys centering accuracy for free. The band of
    feasible centers is [hi-R, lo+R], width 2R-(hi-lo) — maximal greedy packs the
    span to exactly 2R and collapses the band to a point. Measuring the span over
    the SHORTENED hold instead leaves real width to place the center in.

    Returns [(i, hold_end, next_i, lo, hi)] with lo/hi over the hold frames only."""
    n = len(x)
    segs = []
    i = 0
    while i < n:
        lo, hi, j = np.inf, -np.inf, i
        while j < n:
            v = x[j]
            if not np.isnan(v):
                lo2, hi2 = min(lo, v), max(hi, v)
                if hi2 - lo2 > 2.0 * R:
                    break                      # this frame cannot join the hold
                lo, hi = lo2, hi2
            j += 1                             # NaN frames ride along (no constraint)
        if j >= n:                             # final hold: nothing to pan to
            hold_end = next_i = n
        else:
            hold_end = max(i + 1, j - pan_frames)
            next_i = j
        vals = x[i:hold_end]                   # span over what we actually HOLD
        if np.any(~np.isnan(vals)):
            lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        else:
            lo = hi = np.nan
        segs.append((i, hold_end, next_i, lo, hi))
        i = next_i
    return segs


def transit_offset(x, f0, f1, c_from, c_to):
    """Worst |subject - camera| while the camera moves between two holds.

    The holds themselves are guaranteed by construction, but the transit is not:
    the camera is between two positions and the subject is mid-walk. Approximates
    the trajectory stage's accel-limited move with a smoothstep (same ease-in /
    ease-out shape) to get a representative number rather than an exact one."""
    if f1 <= f0:
        return 0.0
    u = (np.arange(f1 - f0) + 0.5) / (f1 - f0)
    cam = c_from + (c_to - c_from) * (3 * u * u - 2 * u ** 3)
    off = np.abs(x[f0:f1] - cam)
    return float(np.nanmax(off)) if np.any(~np.isnan(off)) else 0.0


def pan_span(fit, mode, speed_frac=1.0):
    """Frame range the camera should be moving over, from a fitted walk.

    'crossings' — where the fitted line passes each hold center. The camera then
    travels at the subject's own speed, so he sits at a fixed point in frame for
    the whole walk. Shortest possible pan.

    'walk' — the frames he is actually moving, start to stop. The camera brackets
    his walk exactly: it starts when he starts and stops when he stops. Because
    the two hold centers are usually closer together than his own extremes, the
    camera covers LESS distance over the SAME time, so it moves slower than he
    does and he drifts across the frame during the pan. No speed matching at all.
    """
    if mode == "walk":
        return int(fit["fit_from"]), int(fit["fit_to"])
    a, z = sorted((fit["cross_from"], fit["cross_to"]))
    if speed_frac != 1.0:
        # Camera speed = speed_frac * his walking speed. The camera still has to
        # cover the same distance, so the window stretches by 1/speed_frac. Keep it
        # CENTRED on the crossing midpoint — the instant the two are aligned — so
        # the lag is symmetric: he leads into the frame early in the pan and the
        # camera catches up late, instead of all the error landing on one end.
        mid, half = (a + z) / 2.0, (z - a) / (2.0 * speed_frac)
        a, z = mid - half, mid + half
    return int(round(a)), int(round(z))


def _longest_run(flags):
    """Longest contiguous True run as (start, end); (None, None) if there is none."""
    best_s = best_e = None
    s = None
    for k, v in enumerate(list(flags) + [False]):
        if v and s is None:
            s = k
        elif not v and s is not None:
            if best_s is None or k - s > best_e - best_s:
                best_s, best_e = s, k
            s = None
    return best_s, best_e


def fit_transit(x, b, c_from, c_to, window, speed_frac=0.25, min_speed=0.3,
                method="speed"):
    """Fit a straight line to the subject's WALK between two holds.

    The segment boundary says when the old center stops covering him; it says
    nothing about when he actually walked. Those are different instants, and
    scheduling the pan off the former is what made longer pan windows worse — the
    camera left while he was still behind it.

    The walk is identified by his SPEED, not by his position relative to the two
    hold centers. Bounding it by the centers fails in both directions: the walk
    usually starts well before he reaches `c_from` (so half of it gets discarded),
    and if he settles SHORT of `c_to` the test never registers his arrival and
    keeps fitting the line through however long he then stands still — which is
    what flattened transition 3 to slope 0.9 at r2=0.73. A speed threshold ends
    the window when he actually stops, wherever he happens to stop. It also makes
    the fit independent of the centers, so it no longer drifts as they refine.

    Its slope is his walking speed; extrapolating to where it crosses each hold
    center gives the instants he LEAVES the old framing and ARRIVES at the new one.
    That interval is the natural pan window: pan while he walks, not before, not
    after. Returns None when no clean walk is found — a slow drift has no speed
    peak to lock onto, and fitting a line to it is meaningless."""
    n = len(x)
    d = np.sign(c_to - c_from)
    if d == 0:
        return None
    lo_i, hi_i = max(0, b - window), min(n, b + window)
    seg = x[lo_i:hi_i]
    if np.count_nonzero(~np.isnan(seg)) < 8:
        return None

    if method == "band":
        # ORIGINAL window: frames whose POSITION lies between the two hold centers.
        # Kept for comparison — it truncates the start of the walk (frames below
        # c_from) and never detects arrival when he settles short of c_to, so the
        # fitted slope comes out much shallower than his real walking speed. That
        # makes the camera pan SLOWER than he walks, which is a legitimate look.
        pad = 0.05 * abs(c_to - c_from)
        inside = ((seg - c_from) * d > pad) & ((seg - c_to) * d < -pad) & ~np.isnan(seg)
        best_s, best_e = _longest_run(inside)
        if best_s is None or best_e - best_s < 3:
            return None
        t = np.arange(lo_i + best_s, lo_i + best_e, dtype=float)
        y = x[lo_i + best_s: lo_i + best_e]
        slope, intercept = np.polyfit(t, y, 1)
        if abs(slope) < 1e-6:
            return None
        resid = y - (slope * t + intercept)
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return {"slope": float(slope), "intercept": float(intercept),
                "r2": 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 1.0,
                "fit_from": int(lo_i + best_s), "fit_to": int(lo_i + best_e),
                "cross_from": float((c_from - intercept) / slope),
                "cross_to": float((c_to - intercept) / slope)}

    filled = seg.copy()                            # gradient needs no holes
    idx = np.arange(len(seg))
    ok = ~np.isnan(filled)
    filled[~ok] = np.interp(idx[~ok], idx[ok], filled[ok])
    vel = np.gradient(filled)

    peak = float(np.max(np.abs(vel)))
    thresh = max(min_speed, speed_frac * peak)
    # moving fast enough AND in the direction of the next hold — a reverse
    # excursion inside the window is not this transition
    moving = (np.abs(vel) > thresh) & (np.sign(vel) == d)
    best_s, best_e = _longest_run(moving)
    if best_s is None or best_e - best_s < 3:
        return None
    # the run has to actually carry him most of the way, else it is a wobble
    if abs(filled[best_e - 1] - filled[best_s]) < 0.4 * abs(c_to - c_from):
        return None

    t = np.arange(lo_i + best_s, lo_i + best_e, dtype=float)
    y = x[lo_i + best_s: lo_i + best_e]
    slope, intercept = np.polyfit(t, y, 1)
    if abs(slope) < 1e-6:
        return None
    resid = y - (slope * t + intercept)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 1.0

    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r2),
            "fit_from": int(lo_i + best_s), "fit_to": int(lo_i + best_e),
            "cross_from": float((c_from - intercept) / slope),   # leaves old framing
            "cross_to": float((c_to - intercept) / slope)}       # arrives at new one


def occupancy_center(vals, lo, hi, R):
    """Where to point during a hold, given the freedom the band allows.

    The feasible band [hi-R, lo+R] is a RANGE; minimising pan count says nothing
    about which point in it to use. Take the median of the subject's positions —
    it minimises mean |subject - center|, so the camera is best-centred over the
    time he is actually there, rather than centred on the midpoint of an excursion
    he visited once. Clamped back into the band, which always wins: the band is a
    hard framing guarantee, the median is a preference."""
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (lo + hi) / 2.0 if np.isfinite(lo) else np.nan
    c = float(np.median(vals))
    return min(max(c, hi - R), lo + R)


def main():
    ap = argparse.ArgumentParser(description="Stage 2a: segment into static-camera holds")
    ap.add_argument("pose_json")
    ap.add_argument("-o", "--output", default="data/segments.json")
    ap.add_argument("--coverage", type=float, default=170.0,
                    help="R: how far from the crop center the subject may sit and "
                         "still be framed (px). Segments hold while his range fits 2R")
    ap.add_argument("--coverage-y", type=float, default=80.0,
                    help="same tolerance vertically — only CHECKED, not segmented on "
                         "(pans are the x problem; y barely moves in this footage)")
    ap.add_argument("--pan-time", type=float, default=0.0,
                    help="seconds carved out of the END of each hold for the camera to "
                         "move. Default 0 = contiguous greedy holds; the pan schedule "
                         "comes from the fitted transit instead (see --transit-window)")
    ap.add_argument("--refine-iters", type=int, default=12,
                    help="fixed-point passes: refit the walks, cut them out of the "
                         "holds, re-centre the holds on what remains")
    ap.add_argument("--pan-speed-frac", type=float, default=0.75,
                    help="camera pan speed as a fraction of his fitted walking speed. "
                         "1.0 = match him exactly (he sits still in frame); <1 = pan "
                         "slower so he drifts across frame during the move. Only "
                         "applies to --pan-span crossings")
    ap.add_argument("--pan-span", choices=["crossings", "walk"], default="crossings",
                    help="'crossings' = pan between where the fitted line meets each "
                         "hold center (camera matches his walking speed); 'walk' = pan "
                         "over exactly the frames he is moving (camera starts and stops "
                         "with him, but moves slower — no speed matching)")
    ap.add_argument("--transit-fit", choices=["speed", "band"], default="speed",
                    help="how to pick the frames to fit the walk to: 'speed' = while "
                         "he is actually moving; 'band' = the ORIGINAL, while he is "
                         "between the two hold centers (shallower slope, camera pans "
                         "slower than he walks)")
    ap.add_argument("--transit-window", type=float, default=4.0,
                    help="seconds either side of a segment boundary to search for the "
                         "subject's walk when fitting the transit line")
    ap.add_argument("--presmooth", type=int, default=15, help="jitter pre-smooth (frames)")
    ap.add_argument("--suppress-transients", type=float, default=4.0,
                    help="hold through excursions that return within this many seconds")
    ap.add_argument("--max-bridge", type=int, default=20, help="max gap to interpolate the aim")
    ap.add_argument("--crop-w", type=int, default=640, help="used only to clamp centers "
                                                            "into the source frame")
    ap.add_argument("--crop-h", type=int, default=360)
    args = ap.parse_args()

    d = json.load(open(args.pose_json))
    fps = d["video"]["fps"]
    W, H = d["video"]["width"], d["video"]["height"]

    frames, tx, ty = interpolated_target(d, max_bridge=args.max_bridge)
    frames = np.asarray(frames)
    st = int(round(args.suppress_transients * fps))
    tx = centered_smooth(suppress_transients(tx, args.coverage, st), args.presmooth)
    ty = centered_smooth(suppress_transients(ty, args.coverage_y, st), args.presmooth)
    tx, ty = np.asarray(tx, float), np.asarray(ty, float)

    pan_frames = max(0, int(round(args.pan_time * fps)))
    segs = segment_axis(tx, args.coverage, pan_frames)

    # centers are clamped to keep the crop inside the source frame, exactly as the
    # trajectory stage would have to anyway
    cxmin, cxmax = args.crop_w / 2.0, W - args.crop_w / 2.0
    cymin, cymax = args.crop_h / 2.0, H - args.crop_h / 2.0

    # --- FIXED-POINT REFINEMENT -------------------------------------------------
    # The holds and the transits define each other. A hold's center should be the
    # occupancy median of the frames he is actually STOPPED there — but which
    # frames those are depends on when the walks start and end, and the walk's
    # start/end are where its fitted line crosses the hold centers. So iterate:
    # fit the walks against the current centers, extend each line out to its
    # crossings, cut the walk frames out of the neighbouring holds, and re-centre
    # each hold on what remains. Removing the walk frames is what frees the
    # centers: a hold that no longer has to span the walk has a far smaller
    # x-range, so its feasible band [hi-R, lo+R] opens up from ~1px to hundreds.
    tw = int(round(args.transit_window * fps))
    f0 = int(frames[0])
    nseg = len(segs)
    hold_lo = [segs[k][0] for k in range(nseg)]          # hold frame ranges, refined
    hold_hi = [segs[k][2] for k in range(nseg)]
    centers = []
    for k, (i, j, nxt, lo, hi) in enumerate(segs):
        centers.append(occupancy_center(tx[i:j], lo, hi, args.coverage))

    fits = [None] * nseg
    for it in range(args.refine_iters):
        for k in range(nseg - 1):
            fits[k] = fit_transit(tx, segs[k + 1][0], centers[k], centers[k + 1], tw,
                                  method=args.transit_fit)

        new_lo = [segs[k][0] for k in range(nseg)]
        new_hi = [segs[k][2] for k in range(nseg)]
        for k, fit in enumerate(fits[:-1]):
            if fit is None:
                continue
            ia, iz = pan_span(fit, args.pan_span, args.pan_speed_frac)
            # the walk belongs to neither hold: it ends hold k and starts hold k+1
            new_hi[k] = min(new_hi[k], max(new_lo[k] + 1, ia))
            new_lo[k + 1] = max(new_lo[k + 1], min(new_hi[k + 1] - 1, iz))

        new_centers = []
        for k in range(nseg):
            i, j = new_lo[k], max(new_lo[k] + 1, new_hi[k])
            vals = tx[i:j]
            if np.any(~np.isnan(vals)):
                lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
            else:
                lo = hi = centers[k]
            c = occupancy_center(vals, lo, hi, args.coverage)
            new_centers.append(min(max(c, cxmin), cxmax))

        shift = max(abs(a - b) for a, b in zip(new_centers, centers))
        moved = int(sum(1 for a, b in zip(new_centers, centers) if abs(a - b) > 0.5))
        r2s = [f["r2"] for f in fits[:-1] if f]
        print(f"[refine] iter {it + 1:2d}  max center shift {shift:8.2f}px  "
              f"centers moved {moved:2d}/{nseg}  fits {len(r2s)}/{nseg-1}  "
              f"mean r2 {np.mean(r2s) if r2s else 0:.4f}  "
              f"worst r2 {min(r2s) if r2s else 0:.4f}")
        hold_lo, hold_hi, centers = new_lo, new_hi, new_centers
        if shift < 0.5:
            break
    print(f"[segment] refinement converged after {it + 1} iterations "
          f"(last center shift {shift:.2f}px)")

    out_segs = []
    print(f"\n{'#':>3} {'hold frames':>15} {'dur':>7} {'x range':>13} {'band':>13} "
          f"{'width':>6} {'center':>7} {'mean|off|':>9} {'max|off|':>8} {'y':>4}")
    for k in range(nseg):
        i, j = hold_lo[k], max(hold_lo[k] + 1, hold_hi[k])
        vals = tx[i:j]
        cx = centers[k]
        yv = ty[i:j]
        ylo, yhi = (np.nanmin(yv), np.nanmax(yv)) if np.any(~np.isnan(yv)) else (np.nan, np.nan)
        cy = min(max(occupancy_center(yv, ylo, yhi, args.coverage_y), cymin), cymax)

        lo = float(np.nanmin(vals)) if np.any(~np.isnan(vals)) else cx
        hi = float(np.nanmax(vals)) if np.any(~np.isnan(vals)) else cx
        off = np.abs(vals - cx)
        mean_off = float(np.nanmean(off)) if np.any(~np.isnan(off)) else 0.0
        max_off = float(np.nanmax(off)) if np.any(~np.isnan(off)) else 0.0
        # vertical is not segmented on, so a segment CAN exceed the y tolerance —
        # flag it rather than silently shipping a frame that crops his head
        y_span = (yhi - ylo) if np.isfinite(ylo) else 0.0
        y_flag = "OVER" if y_span > 2 * args.coverage_y else "ok"

        band_lo, band_hi = hi - args.coverage, lo + args.coverage
        print(f"{k:3d} {frames[i]:7d}-{frames[j-1]:<7d} {(j-i)/fps:6.1f}s "
              f"{lo:6.0f}-{hi:<6.0f} {band_lo:6.0f}-{band_hi:<6.0f} "
              f"{band_hi-band_lo:6.1f} {cx:7.1f} {mean_off:9.1f} {max_off:8.1f} {y_flag:>4}")
        out_segs.append({
            "index": k,
            "start_frame": int(frames[i]), "end_frame": int(frames[j - 1]) + 1,
            "frames": int(j - i),
            "center": [round(float(cx), 3), round(float(cy), 3)],
            "x_span": [round(float(lo), 1), round(float(hi), 1)],
            "band": [round(float(band_lo), 1), round(float(band_hi), 1)],
            "band_width": round(float(band_hi - band_lo), 1),
            "mean_offset": round(mean_off, 1), "max_offset": round(max_off, 1),
            "y_span": round(float(y_span), 1), "y_within_tolerance": y_flag == "ok",
        })

    print(f"\n{'pan':>4} {'boundary':>9} {'walk speed':>11} {'r2':>6} {'leaves':>8} "
          f"{'arrives':>8} {'duration':>9} {'max|off|':>8}")
    worst_transit = 0.0
    for k in range(nseg - 1):
        b = segs[k + 1][0]
        fit = fits[k]
        if fit is None:
            print(f"{k:4d} {f0+b:9d}   (no clean walk found — fell back to boundary)")
            out_segs[k]["transit"] = None
            continue
        c_from, c_to = centers[k], centers[k + 1]
        ia, iz = pan_span(fit, args.pan_span, args.pan_speed_frac)
        t = transit_offset(tx, max(ia, 0), min(iz, len(tx)), c_from, c_to)
        worst_transit = max(worst_transit, t)
        out_segs[k]["transit"] = {
            "slope_px_per_frame": round(fit["slope"], 3),
            "intercept": round(fit["intercept"], 3),
            "r2": round(fit["r2"], 4),
            "fit_from_frame": f0 + fit["fit_from"], "fit_to_frame": f0 + fit["fit_to"],
            "pan_start_frame": f0 + ia, "pan_end_frame": f0 + iz,
            "duration_s": round((iz - ia) / fps, 2),
            "boundary_frame": f0 + int(b),
            "max_offset": round(t, 1),
        }
        print(f"{k:4d} {f0+b:9d} {fit['slope']:9.2f}px/f {fit['r2']:6.3f} "
              f"{f0+ia:8d} {f0+iz:8d} {(iz-ia)/fps:8.2f}s {t:8.1f}")

    centers = np.array([s["center"][0] for s in out_segs])
    pan_dist = float(np.abs(np.diff(centers)).sum()) if len(centers) > 1 else 0.0
    weights = np.array([s["frames"] for s in out_segs], float)
    overall_mean_off = float(np.average([s["mean_offset"] for s in out_segs], weights=weights))

    out = {
        "source": {"width": W, "height": H, "fps": fps, "path": d["video"]["path"]},
        "params": {"coverage": args.coverage, "coverage_y": args.coverage_y,
                   "pan_time": args.pan_time, "pan_frames": pan_frames,
                   "transit_fit": args.transit_fit, "pan_span": args.pan_span,
                   "pan_speed_frac": args.pan_speed_frac,
                   "presmooth": args.presmooth,
                   "suppress_transients": args.suppress_transients,
                   "max_bridge": args.max_bridge,
                   "crop_w": args.crop_w, "crop_h": args.crop_h,
                   "start_frame": int(frames[0]), "end_frame": int(frames[-1]) + 1},
        "summary": {"segments": len(out_segs), "pans": max(len(out_segs) - 1, 0),
                    "total_pan_distance": round(pan_dist, 1),
                    "mean_offset": round(overall_mean_off, 1),
                    "median_band_width": round(float(np.median([s["band_width"] for s in out_segs])), 1),
                    "worst_transit_offset": round(worst_transit, 1),
                    "pan_time": args.pan_time,
                    "shortest_segment_s": round(float(min(s["frames"] for s in out_segs) / fps), 1),
                    "median_segment_s": round(float(np.median([s["frames"] for s in out_segs]) / fps), 1)},
        "segments": out_segs,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    json.dump(out, open(args.output, "w"), indent=1)
    s = out["summary"]
    print(f"\n[segment] {s['segments']} holds -> {s['pans']} pans "
          f"(median hold {s['median_segment_s']}s, shortest {s['shortest_segment_s']}s)")
    print(f"[segment] mean |subject-center| {s['mean_offset']}px, "
          f"total pan distance {s['total_pan_distance']:.0f}px")
    print(f"[segment] centering band width: median {s['median_band_width']}px "
          f"(0 = greedy packed the hold solid, no freedom to place the center)")
    print(f"[segment] worst |subject-camera| DURING a pan: {s['worst_transit_offset']}px"
          f"{'  <- EXCEEDS coverage' if s['worst_transit_offset'] > args.coverage else ''}")
    bad = [s2["index"] for s2 in out_segs if not s2["y_within_tolerance"]]
    if bad:
        print(f"[segment] WARNING: segments {bad} exceed the vertical tolerance "
              f"(+-{args.coverage_y:g}px) — they need a y move, not just a pan")
    print(f"[segment] wrote {args.output}")


if __name__ == "__main__":
    main()
