#!/usr/bin/env python3
"""
Plot the camera crop's horizontal center position (x) over time.

Example:
    python plot_position.py data/camerapath_640_final.json -o data/position_x.png
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Plot camera x position over time")
    ap.add_argument("camerapath_json")
    ap.add_argument("-o", "--output", default="data/position_x.png")
    args = ap.parse_args()

    cp = json.load(open(args.camerapath_json))
    fps = cp["source"]["fps"]
    cw = cp["output"]["width"]
    sw = cp["source"]["width"]
    cmap = {c["frame"]: c["crop"] for c in cp["frames"]}
    frames = np.array(sorted(cmap))
    cx = np.array([cmap[f][0] + cw / 2 for f in frames], float)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(frames, cx, color="#37c", lw=1.0)
    ax.axhline(sw / 2, color="#999", ls="--", lw=0.8, label="source frame center")
    ax.set_ylabel("camera center x (px, source frame)")
    ax.set_xlabel("source frame number")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"Camera x position — {os.path.basename(args.camerapath_json)}  "
                 f"(range {cx.min():.0f}–{cx.max():.0f} px)", fontsize=11, loc="left")

    secax = ax.secondary_xaxis("top", functions=(lambda f: f / fps, lambda t: t * fps))
    secax.set_xlabel("time (s)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=110)
    print(f"[position] wrote {args.output}")
    print(f"[position] x range {cx.min():.0f}–{cx.max():.0f} px "
          f"(source width {sw})")


if __name__ == "__main__":
    main()
