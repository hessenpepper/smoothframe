#!/usr/bin/env python3
"""
Plot two shaded horizontal-extent regions over time (panning / x only):
  - CAMERA frame: the crop's left..right x edges (from a stage-2 camerapath)
  - HEAD target box: the instructor head_box left..right x edges (interpolated)

If the orange head band ever pokes outside the blue camera band, the head is
being cut off — so this plot reads as a containment / margin check.

Example:
    python plot_regions.py data/pose_v2_22-32.json data/camerapath_c170.json \
        -o data/regions_x.png
"""
import argparse
import json
import os

import numpy as np

from scene_map import classify_tracks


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


def head_extents(d, frames, max_bridge=20):
    """Instructor head_box left/right x edges on `frames` (NaN where unknown).
    Shared with stage 2's auto-tuner, which scores candidate paths on the margin
    these edges leave inside the crop."""
    _, stage, _ = classify_tracks(d)
    stage = set(stage)
    of, ol, orr = [], [], []
    for f in d["frames"]:
        best = None
        for p in f["people"]:
            if p["id"] in stage and p.get("head_box"):
                hb = p["head_box"]
                area = (hb[2] - hb[0]) * (hb[3] - hb[1])
                if best is None or area > best[1]:
                    best = (hb, area)
        if best is not None:
            of.append(f["frame"]); ol.append(best[0][0]); orr.append(best[0][2])
    of = np.array(of)
    return (interp_gap(frames, of, np.array(ol, float), max_bridge),
            interp_gap(frames, of, np.array(orr, float), max_bridge))


def main():
    ap = argparse.ArgumentParser(description="Shaded camera vs head-box x-extent regions")
    ap.add_argument("pose_json")
    ap.add_argument("camerapath_json")
    ap.add_argument("-o", "--output", default="data/regions_x.png")
    ap.add_argument("--max-bridge", type=int, default=20)
    args = ap.parse_args()

    d = json.load(open(args.pose_json))
    fps = d["video"]["fps"]
    W = d["video"]["width"]

    cp = json.load(open(args.camerapath_json))
    cw = cp["output"]["width"]
    cmap = {c["frame"]: c["crop"] for c in cp["frames"]}
    frames = np.array(sorted(cmap))
    cam_l = np.array([cmap[f][0] for f in frames], float)
    cam_r = cam_l + cw

    head_l, head_r = head_extents(d, frames, args.max_bridge)

    # margin: how far the head edges sit inside the camera frame (min of the two sides)
    margin = np.minimum(head_l - cam_l, cam_r - head_r)
    min_margin = np.nanmin(margin)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.fill_between(frames, cam_l, cam_r, color="#37c", alpha=0.25,
                    label=f"camera frame (L–R, {cw}px wide)")
    ax.fill_between(frames, head_l, head_r, color="#e0603a", alpha=0.55,
                    label="instructor head_box (L–R)")
    ax.set_ylim(0, W)
    ax.set_ylabel("x coordinate (px)  [0 = left]")
    ax.set_xlabel("source frame number")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    secax = ax.secondary_xaxis("top", functions=(lambda f: f / fps, lambda t: t * fps))
    secax.set_xlabel("time (s)")
    ax.set_title(f"Camera frame vs head target — x extents  "
                 f"(min head margin inside frame: {min_margin:.0f}px)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=110)
    print(f"[regions] wrote {args.output}")
    print(f"[regions] min head margin inside camera frame: {min_margin:.0f}px "
          f"({'HEAD CLIPPED' if min_margin < 0 else 'contained'})")


if __name__ == "__main__":
    main()
