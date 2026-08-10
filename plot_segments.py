#!/usr/bin/env python3
"""
Visualise a stage-2a segmentation: static holds vs the subject's actual path.

Each segment is drawn as a shaded coverage band (center +/- R) spanning its
frames, with the chosen hold center as a solid line. The subject's path runs on
top in grey — so the plot reads as "does he stay inside the band, and where in
the band does he actually spend his time". Wherever the grey line rides the edge
of a band, the hold is at its framing limit.

Pass --camerapath to overlay a reactive stage-2 path for comparison: the number
of distinct level changes is the pan count, so the two approaches can be read
against each other directly.

Example:
    python plot_segments.py data/segments_640.json data/pose_v2_22-32.json \
        --camerapath data/camerapath_640_auto.json -o data/segments.png
"""
import argparse
import json
import os

import numpy as np

from plot_target import interpolated_target
from stage2_plan import centered_smooth, suppress_transients


def main():
    ap = argparse.ArgumentParser(description="Plot stage-2a segments vs subject path")
    ap.add_argument("segments_json")
    ap.add_argument("pose_json")
    ap.add_argument("--camerapath", help="optional reactive camerapath to overlay")
    ap.add_argument("-o", "--output", default="data/segments.png")
    args = ap.parse_args()

    sg = json.load(open(args.segments_json))
    fps = sg["source"]["fps"]
    R = sg["params"]["coverage"]
    segs = sg["segments"]

    d = json.load(open(args.pose_json))
    frames, tx, _ = interpolated_target(d, max_bridge=sg["params"]["max_bridge"])
    st = int(round(sg["params"]["suppress_transients"] * fps))
    tx = centered_smooth(suppress_transients(tx, R, st), sg["params"]["presmooth"])
    frames, tx = np.asarray(frames), np.asarray(tx, float)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 6))
    f_origin = sg["params"]["start_frame"]        # fits are in index space

    for k, s in enumerate(segs):
        f0, f1 = s["start_frame"], s["end_frame"]
        c = s["center"][0]
        ax.fill_between([f0, f1], [c - R] * 2, [c + R] * 2, color="#37c", alpha=0.16, lw=0)
        ax.plot([f0, f1], [c, c], color="#37c", lw=2.4,
                label="static hold (center ± coverage)" if k == 0 else None)
        ax.annotate(f"{k}", (f0 + (f1 - f0) / 2, c), fontsize=8, color="#37c",
                    ha="center", va="bottom", weight="bold")

        # The fitted WALK across the boundary. The line is fitted only to the frames
        # he is genuinely in transit (thick red); extending it to where it crosses
        # each hold center (thin dashed) gives the instants he leaves the old framing
        # and arrives at the new — i.e. when the pan should start and stop.
        tr = s.get("transit")
        if tr and k + 1 < len(segs):
            c2 = segs[k + 1]["center"][0]
            m, q = tr["slope_px_per_frame"], tr["intercept"]
            ax.axvspan(tr["pan_start_frame"], tr["pan_end_frame"], color="#c04",
                       alpha=0.10, lw=0, label="pan window (from fit)" if k == 0 else None)
            ff = np.array([tr["pan_start_frame"], tr["pan_end_frame"]], float) - f_origin
            ax.plot(ff + f_origin, m * ff + q, color="#c04", lw=1.2, ls="--",
                    label="fitted walk (extrapolated)" if k == 0 else None)
            fi = np.array([tr["fit_from_frame"], tr["fit_to_frame"]], float) - f_origin
            ax.plot(fi + f_origin, m * fi + q, color="#c04", lw=2.6,
                    label="fitted walk (fit range)" if k == 0 else None)
            for cc in (c, c2):                   # crossing markers
                ax.plot([(cc - q) / m + f_origin], [cc], "o", ms=5, color="#c04", zorder=8)
            ax.annotate(f"{m:+.1f}px/f\nr²={tr['r2']:.3f}",
                        ((tr["pan_start_frame"] + tr["pan_end_frame"]) / 2, (c + c2) / 2),
                        fontsize=7, color="#c04", ha="center", va="center",
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))

    ax.plot(frames, tx, color="#555", lw=1.0, label="instructor (head_box cx)", zorder=5)

    if args.camerapath:
        cp = json.load(open(args.camerapath))
        cf = np.array([c["frame"] for c in cp["frames"]])
        cx = np.array([c["center"][0] for c in cp["frames"]])
        npans = int(np.count_nonzero(np.diff((np.abs(np.diff(cx)) > 1e-9).astype(int)) > 0))
        ax.plot(cf, cx, color="#e0603a", lw=1.3, alpha=0.9,
                label=f"reactive camerapath ({npans} pans)", zorder=6)

    s = sg["summary"]
    ax.set_ylabel("x position (px)")
    ax.set_xlabel("source frame number")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9, ncol=3)
    secax = ax.secondary_xaxis("top", functions=(lambda f: f / fps, lambda t: t * fps))
    secax.set_xlabel("time (s)")
    ax.set_title(f"Stage-2a segmentation — {s['segments']} static holds, {s['pans']} pans "
                 f"(coverage ±{R:g}px, mean |subject−center| {s['mean_offset']}px)",
                 fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=110)
    print(f"[segments] wrote {args.output}")


if __name__ == "__main__":
    main()
