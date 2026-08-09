#!/usr/bin/env python3
"""
Plot three x-position lines over time: camera crop LEFT edge, camera crop
RIGHT edge, and the instructor's aim-point (head_box center).

Example:
    python plot_camera_lines.py data/pose_v2_22-32.json data/camerapath_640_final.json \
        -o data/camera_lines.png
"""
import argparse
import json
import os

import numpy as np

from scene_map import classify_tracks
from stage2_plan import centered_smooth


def interp_gap(frames, obs_f, obs_v, max_bridge):
    """np.interp with NaN in gaps larger than max_bridge / outside the range."""
    if len(obs_f) < 2:
        return np.full(frames.shape, np.nan)
    raw = np.interp(frames, obs_f, obs_v)
    idx = np.clip(np.searchsorted(obs_f, frames), 1, len(obs_f) - 1)
    gap_ok = (obs_f[idx] - obs_f[idx - 1]) <= max_bridge
    inside = (frames >= obs_f[0]) & (frames <= obs_f[-1])
    out = np.full(frames.shape, np.nan)
    keep = gap_ok & inside
    out[keep] = raw[keep]
    return out


def main():
    ap = argparse.ArgumentParser(description="Plot camera left/right edges vs instructor center (x)")
    ap.add_argument("pose_json")
    ap.add_argument("camerapath_json")
    ap.add_argument("-o", "--output", default="data/camera_lines.png")
    ap.add_argument("--max-bridge", type=int, default=20)
    ap.add_argument("--start-frame", type=int, default=None, help="zoom window start (source frame)")
    ap.add_argument("--nframes", type=int, default=None, help="zoom window length (frames)")
    ap.add_argument("--smooth-window", type=int, default=15,
                     help="weighted-average window in samples (centered moving average, default 15)")
    args = ap.parse_args()

    d = json.load(open(args.pose_json))
    fps = d["video"]["fps"]
    W = d["video"]["width"]
    _, stage, _ = classify_tracks(d)
    stage = set(stage)

    # instructor head_box center x per sampled frame (largest head_box)
    of, ocx = [], []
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
            of.append(f["frame"]); ocx.append((hb[0] + hb[2]) / 2)
    of = np.array(of)

    cp = json.load(open(args.camerapath_json))
    cw = cp["output"]["width"]
    cmap = {c["frame"]: c["crop"] for c in cp["frames"]}
    frames = np.array(sorted(cmap))
    cam_l = np.array([cmap[f][0] for f in frames], float)
    cam_r = cam_l + cw

    inst_cx = interp_gap(frames, of, np.array(ocx, float), args.max_bridge)
    inst_cx_avg = centered_smooth(inst_cx, args.smooth_window)

    if args.start_frame is not None:
        end = args.start_frame + (args.nframes or (frames.max() - args.start_frame))
        keep = (frames >= args.start_frame) & (frames <= end)
        frames, cam_l, cam_r, inst_cx, inst_cx_avg = (
            frames[keep], cam_l[keep], cam_r[keep], inst_cx[keep], inst_cx_avg[keep])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(frames, cam_l, color="#37c", lw=1.0, label=f"camera LEFT edge")
    ax.plot(frames, cam_r, color="#1b5", lw=1.0, label=f"camera RIGHT edge")
    ax.plot(frames, inst_cx, color="#e0603a", lw=0.8, alpha=0.6, label="instructor center (head_box)")
    ax.plot(frames, inst_cx_avg, color="#9333c7", lw=1.6,
            label=f"instructor center, weighted avg (window={args.smooth_window})")
    if args.start_frame is None:
        ax.set_ylim(0, W)
    ax.set_ylabel("x coordinate (px)  [0 = left of source frame]")
    ax.set_xlabel("source frame number")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    secax = ax.secondary_xaxis("top", functions=(lambda f: f / fps, lambda t: t * fps))
    secax.set_xlabel("time (s)")
    ax.set_title(f"Camera crop edges vs instructor center — x  ({cw}px wide crop)",
                 fontsize=11, loc="left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=110)
    print(f"[camera_lines] wrote {args.output}")


if __name__ == "__main__":
    main()
