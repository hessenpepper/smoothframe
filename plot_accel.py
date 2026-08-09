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
    args = ap.parse_args()

    cp = json.load(open(args.camerapath_json))
    fps = cp["source"]["fps"]
    cw = cp["output"]["width"]
    cmap = {c["frame"]: c["crop"] for c in cp["frames"]}
    frames = np.array(sorted(cmap))
    cx = np.array([cmap[f][0] + cw / 2 for f in frames], float)

    vel = np.diff(cx)                     # px/frame
    acc = np.diff(vel)                    # px/frame^2
    fv = frames[1:]
    fa = frames[2:]
    max_speed = cp["params"].get("max_speed_x")
    peak_acc = np.max(np.abs(acc)) if len(acc) else 0.0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True)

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
    ax2.set_title(f"Camera pan acceleration  (peak |a| = {peak_acc:.1f} px/frame$^2$)",
                  fontsize=10, loc="left")

    secax = ax1.secondary_xaxis("top", functions=(lambda f: f / fps, lambda t: t * fps))
    secax.set_xlabel("time (s)")
    fig.suptitle(f"Camera motion — {os.path.basename(args.camerapath_json)}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=110)
    print(f"[accel] wrote {args.output}")
    print(f"[accel] peak velocity {np.max(np.abs(vel)):.1f} px/frame, "
          f"peak acceleration {peak_acc:.1f} px/frame^2")


if __name__ == "__main__":
    main()
