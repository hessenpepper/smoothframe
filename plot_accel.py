#!/usr/bin/env python3
"""
Plot the camera's horizontal velocity and acceleration over time (panning / x).

Camera center x -> velocity (px/frame) -> acceleration (px/frame^2). The speed
clamp bounds velocity, but nothing yet bounds ACCELERATION, so pan starts/stops
show up as accel spikes = the jerk an easing/accel-limit would smooth out.

Example:
    python plot_accel.py data/camerapath_640b.json -o data/accel_x.png
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Plot camera velocity + acceleration (x)")
    ap.add_argument("camerapath_json")
    ap.add_argument("-o", "--output", default="data/accel_x.png")
    ap.add_argument("--start-frame", type=int, help="zoom: first source frame to plot")
    ap.add_argument("--nframes", type=int, help="zoom: number of frames to plot")
    ap.add_argument("--pose", help="pose JSON: also plot the instructor aim vs camera "
                                   "center, so motion can be read against the subject")
    args = ap.parse_args()

    cp = json.load(open(args.camerapath_json))
    fps = cp["source"]["fps"]
    cw = cp["output"]["width"]
    # Prefer the sub-pixel camera center (stage 2 solves in float); fall back to
    # the integer crop rect for older paths, where accel floors out at 1px.
    fmap = {c["frame"]: c for c in cp["frames"]}
    frames = np.array(sorted(fmap))
    subpixel = "center" in fmap[frames[0]]
    if subpixel:
        cx = np.array([fmap[f]["center"][0] for f in frames], float)
    else:
        cx = np.array([fmap[f]["crop"][0] + cw / 2 for f in frames], float)

    # differentiate over the FULL path, then window — so a zoom's edge samples
    # are real derivatives, not artifacts of the slice.
    vel = np.diff(cx)                     # px/frame
    acc = np.diff(vel)                    # px/frame^2
    fv = frames[1:]
    fa = frames[2:]
    max_speed = cp["params"].get("max_speed_x")

    lo, hi = frames[0], frames[-1]
    if args.start_frame is not None:
        lo = args.start_frame
        hi = lo + args.nframes if args.nframes else frames[-1]
        win = (frames >= lo) & (frames <= hi)
        frames, cx = frames[win], cx[win]
        wv = (fv >= lo) & (fv <= hi)
        fv, vel = fv[wv], vel[wv]
        wa = (fa >= lo) & (fa <= hi)
        fa, acc = fa[wa], acc[wa]
        if not len(vel):
            raise SystemExit(f"no frames in window {lo}..{hi}")

    peak_acc = np.max(np.abs(acc)) if len(acc) else 0.0

    # optional: the instructor's own position, to read camera motion against
    aim = None
    if args.pose:
        from plot_target import interpolated_target
        pd = json.load(open(args.pose))
        pf, ptx, _ = interpolated_target(pd, max_bridge=cp["params"].get("max_bridge", 20))
        pf = np.asarray(pf)
        m = (pf >= frames[0]) & (pf <= frames[-1])
        aim = (pf[m], np.asarray(ptx)[m])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    npanel = 3 if aim is not None else 2
    fig, axes = plt.subplots(npanel, 1, figsize=(13, 3.2 * npanel), sharex=True)
    if aim is not None:
        ax0, ax1, ax2 = axes
        # Which band to shade depends on which stage 2 made the path. The segmenter
        # has a COVERAGE radius (how far he may sit from center and still be framed
        # — a guarantee the holds are solved against); the reactive controller has a
        # DEADZONE (how far he may stray before a pan is triggered). They look alike
        # on the plot but mean opposite things: one is an outcome, one is a trigger.
        band = cp["params"].get("coverage")
        if band:
            band_label, subtitle = "coverage", (
                "Subject vs camera  — each hold is solved so he stays inside the "
                "coverage band; the camera moves only between holds")
        else:
            band = cp["params"].get("deadzone_x")
            band_label, subtitle = "deadzone", (
                "Subject vs camera  — camera holds while the instructor stays "
                "in the deadzone, then pans to re-center")
        ax0.plot(aim[0], aim[1], color="#888", lw=1.0, label="instructor (head_box cx)")
        ax0.plot(frames, cx, color="#37c", lw=1.6, label="camera center")
        if band:
            ax0.fill_between(frames, cx - band, cx + band, color="#37c",
                             alpha=0.12, lw=0, label=f"{band_label} ±{band:g}px")
        ax0.set_ylabel("x position (px)")
        ax0.grid(True, alpha=0.3)
        ax0.legend(loc="upper right", fontsize=8, ncol=3)
        ax0.set_title(subtitle, fontsize=10, loc="left")
    else:
        ax1, ax2 = axes

    ax1.plot(fv, vel, color="#37c", lw=1.0)
    if max_speed:
        ax1.axhline(max_speed, color="#999", ls="--", lw=0.8)
        ax1.axhline(-max_speed, color="#999", ls="--", lw=0.8, label=f"speed clamp ±{max_speed}")
        ax1.legend(loc="upper right", fontsize=9)
    ax1.set_ylabel("velocity (px/frame)")
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f"Camera pan velocity  (peak |v| = {np.max(np.abs(vel)):.1f} px/frame)",
                  fontsize=10, loc="left")

    ax2.plot(fa, acc, color="#e0603a", lw=1.0)
    ax2.set_ylabel("acceleration (px/frame$^2$)")
    ax2.set_xlabel("source frame number")
    ax2.grid(True, alpha=0.3)
    ax2.set_title(f"Camera pan acceleration  (peak |a| = {peak_acc:.3f} px/frame$^2$)",
                  fontsize=10, loc="left")

    top = axes[0]
    secax = top.secondary_xaxis("top", functions=(lambda f: f / fps, lambda t: t * fps))
    secax.set_xlabel("time (s)")
    src = "sub-pixel camera center" if subpixel else "integer crop rect (quantized)"
    span = f"  frames {frames[0]}–{frames[-1]}" if args.start_frame is not None else ""
    fig.suptitle(f"Camera motion — {os.path.basename(args.camerapath_json)}  [{src}]{span}",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=110)
    print(f"[accel] wrote {args.output}")
    print(f"[accel] source: {src}")
    print(f"[accel] peak velocity {np.max(np.abs(vel)):.3f} px/frame, "
          f"peak acceleration {peak_acc:.3f} px/frame^2")


if __name__ == "__main__":
    main()
