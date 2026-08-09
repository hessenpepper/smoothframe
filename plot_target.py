#!/usr/bin/env python3
"""
Plot the interpolated instructor target path over time — the aim point stage 2
will follow (head_box center), interpolated across the frames we didn't detect.

x = source frame number, y = target coordinate (default the y/vertical axis).
This is the raw target BEFORE any smoothing, so it shows the true motion +
jitter the path planner has to tame.

Example:
    python plot_target.py data/pose_v2_5min.json -o data/target_y.png --axis y
"""
import argparse
import json
import os

import numpy as np

from scene_map import classify_tracks


def interpolated_target(d, stage_tracks=None, max_bridge=20):
    """Per-frame interpolated instructor aim point (head_box center).

    Returns (frames, cx, cy) numpy arrays over [start_frame, end_frame); cx/cy
    are NaN on frames with no target within `max_bridge` of a real observation."""
    if stage_tracks is None:
        _, stage_tracks, _ = classify_tracks(d)
    stage = set(stage_tracks)

    obs_f, obs_x, obs_y = [], [], []
    for f in d["frames"]:
        best = None
        for p in f["people"]:
            if p["id"] in stage and p.get("head_box"):
                hb = p["head_box"]
                area = (hb[2] - hb[0]) * (hb[3] - hb[1])
                if best is None or area > best[1]:
                    best = (hb, area)
        if best is not None:
            hb = best[0]
            obs_f.append(f["frame"])
            obs_x.append((hb[0] + hb[2]) / 2.0)
            obs_y.append((hb[1] + hb[3]) / 2.0)
    obs_f = np.array(obs_f)

    start = d["params"].get("start_frame", 0)
    end = d["params"].get("end_frame", d["video"]["frame_count"])
    frames = np.arange(start, end)
    cx = np.full(frames.shape, np.nan)
    cy = np.full(frames.shape, np.nan)
    if len(obs_f) >= 2:
        raw_x = np.interp(frames, obs_f, obs_x)
        raw_y = np.interp(frames, obs_f, obs_y)
        # blank out frames sitting in a gap larger than max_bridge
        idx = np.searchsorted(obs_f, frames)
        idx = np.clip(idx, 1, len(obs_f) - 1)
        gap_ok = (obs_f[idx] - obs_f[idx - 1]) <= max_bridge
        inside = (frames >= obs_f[0]) & (frames <= obs_f[-1])
        keep = gap_ok & inside
        cx[keep] = raw_x[keep]
        cy[keep] = raw_y[keep]
    return frames, cx, cy


def main():
    ap = argparse.ArgumentParser(description="Plot interpolated instructor target vs frame")
    ap.add_argument("pose_json")
    ap.add_argument("-o", "--output", default="data/target_plot.png")
    ap.add_argument("--axis", choices=["y", "x", "both"], default="y")
    ap.add_argument("--max-bridge", type=int, default=20)
    ap.add_argument("--camerapath", default=None,
                    help="overlay the camera (crop) center from a stage-2 path JSON")
    args = ap.parse_args()

    d = json.load(open(args.pose_json))
    fps = d["video"]["fps"]
    W, H = d["video"]["width"], d["video"]["height"]
    frames, cx, cy = interpolated_target(d, max_bridge=args.max_bridge)

    cam = {"x": None, "y": None}
    if args.camerapath:
        cp = json.load(open(args.camerapath))
        cw, ch = cp["output"]["width"], cp["output"]["height"]
        cmap = {c["frame"]: c["crop"] for c in cp["frames"]}
        cam["x"] = np.array([cmap[f][0] + cw / 2 if f in cmap else np.nan for f in frames])
        cam["y"] = np.array([cmap[f][1] + ch / 2 if f in cmap else np.nan for f in frames])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def cover(a):
        return 100.0 * np.count_nonzero(~np.isnan(a)) / len(a)

    panels = ["y"] if args.axis == "y" else (["x"] if args.axis == "x" else ["x", "y"])
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 3.4 * len(panels)), sharex=True)
    if len(panels) == 1:
        axes = [axes]

    for ax, which in zip(axes, panels):
        series, lim, color = (cy, H, "#2b7") if which == "y" else (cx, W, "#37c")
        ax.plot(frames, series, color="#bbb", lw=1.0,
                label="instructor target" if cam[which] is not None else None)
        if cam[which] is not None:
            ax.plot(frames, cam[which], color="#e0603a", lw=1.8, label="camera center")
            ax.legend(loc="upper right", fontsize=9)
        else:
            ax.plot(frames, series, color=color, lw=1.0)
        ax.set_ylim(0, lim)
        if which == "y":
            ax.invert_yaxis()  # image y grows downward; flip so 'up' = higher in room
        ax.set_ylabel(f"{which} (px)  [0={'top' if which=='y' else 'left'}]")
        ax.grid(True, alpha=0.3)
        ax.set_title(f"{which.upper()}: instructor target vs camera center  "
                     f"(target range {np.nanmax(series)-np.nanmin(series):.0f}px, "
                     f"coverage {cover(series):.0f}%)", fontsize=10, loc="left")

    axes[-1].set_xlabel("source frame number")
    # top-axis in seconds for readability
    secax = axes[0].secondary_xaxis("top", functions=(lambda f: f / fps, lambda t: t * fps))
    secax.set_xlabel("time (s)")

    fig.suptitle(f"Interpolated instructor aim path — {os.path.basename(args.pose_json)}",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=110)
    print(f"[plot] wrote {args.output}")
    print(f"[plot] y range {np.nanmax(cy)-np.nanmin(cy):.0f}px, "
          f"x range {np.nanmax(cx)-np.nanmin(cx):.0f}px, "
          f"coverage y={cover(cy):.0f}% x={cover(cx):.0f}%")


if __name__ == "__main__":
    main()
