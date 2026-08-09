#!/usr/bin/env python3
"""
Scene map — auto-derive the STAGE region and AUDIENCE region from a stage-1
pose JSON, with no new model. Uses behavior over time:

  audience = static, long-dwell, face-hidden tracks (fixed seats)
  stage    = where facing / standing / moving detections occur

Emits a per-camera calibration (regions as polygons + a y-split) and an
overlay image so you can eyeball it.

Example:
    python scene_map.py data/pose_5min.json --bg data/clean_frame.png \
        -o data/scene_map.png --json data/scene_regions.json
"""
import argparse
import json
import os

import cv2
import numpy as np


def foot(box):
    """Bottom-center of a box — where the person meets the floor."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, float(y2))


def track_stats(d):
    """Aggregate per-track behavior."""
    from collections import defaultdict
    tr = defaultdict(lambda: {"feet": [], "face": 0, "stand": 0, "n": 0, "t": []})
    for f in d["frames"]:
        for p in f["people"]:
            tid = p["id"]
            if tid is None:
                continue
            s = tr[tid]
            s["feet"].append(foot(p["box"]))
            s["face"] += 1 if p.get("face_visible") else 0
            s["stand"] += 1 if p.get("posture") == "standing" else 0
            s["n"] += 1
            s["t"].append(f["t"])
    out = {}
    for tid, s in tr.items():
        feet = np.array(s["feet"])
        span = s["t"][-1] - s["t"][0]
        cx_std = float(feet[:, 0].std())
        out[tid] = {
            "n": s["n"], "span": span,
            "face_frac": s["face"] / s["n"],
            "stand_frac": s["stand"] / s["n"],
            "cx_std": cx_std,
            "mean_foot": (float(feet[:, 0].mean()), float(feet[:, 1].mean())),
            "feet": feet,
        }
    return out


def classify_tracks(d, min_span=8.0, stand_tol=0.05, static_cx=40.0,
                    min_stand_seconds=3.0):
    """Label each track as 'audience' | 'stage' | 'ignore' from behavior.

      audience = long-dwell + static + essentially never standing (a seat)
      stage    = stands for at least `min_stand_seconds` (the instructor) —
                 NOT merely 'ever standing', which also catches students who
                 stand up or walk in for a moment
      ignore   = transient walkers / ambiguous

    Returns (audience_tracks, stage_tracks, stats)."""
    fps = d["video"]["fps"]
    every = d["params"].get("detect_every", 1)
    stats = track_stats(d)
    audience_tracks, stage_tracks = [], []
    for tid, s in stats.items():
        stand_count = s["stand_frac"] * s["n"]
        stand_seconds = stand_count * every / fps
        if (s["span"] >= min_span and s["stand_frac"] < stand_tol
                and s["cx_std"] <= static_cx):
            audience_tracks.append(tid)
        elif s["stand_frac"] >= stand_tol and stand_seconds >= min_stand_seconds:
            stage_tracks.append(tid)
    return sorted(audience_tracks), sorted(stage_tracks), stats


def main():
    ap = argparse.ArgumentParser(description="Derive stage/audience regions from pose JSON")
    ap.add_argument("pose_json")
    ap.add_argument("--bg", default=None, help="background frame image for the overlay")
    ap.add_argument("-o", "--output", default="data/scene_map.png")
    ap.add_argument("--json", default="data/scene_regions.json", help="regions output")
    ap.add_argument("--min-span", type=float, default=8.0, help="dwell(s) to call a seat 'static'")
    ap.add_argument("--stand-tol", type=float, default=0.05,
                    help="stand_frac below this = seated; at/above = stage actor")
    ap.add_argument("--static-cx", type=float, default=40.0, help="max cx std(px) for 'static'")
    args = ap.parse_args()

    d = json.load(open(args.pose_json))
    W, H = d["video"]["width"], d["video"]["height"]
    audience_tracks, stage_tracks, stats = classify_tracks(
        d, args.min_span, args.stand_tol, args.static_cx)

    # audience region = every foot point of the seated tracks
    audience_feet = np.array([pt for tid in audience_tracks for pt in stats[tid]["feet"]]) \
        if audience_tracks else np.empty((0, 2))
    # stage region = feet of genuinely STANDING detections (cleanest anchor)
    stage_feet = np.array([foot(p["box"]) for f in d["frames"] for p in f["people"]
                           if p.get("posture") == "standing"]) \
        if any(True for f in d["frames"] for p in f["people"]
               if p.get("posture") == "standing") else np.empty((0, 2))

    # y-split prior: stage sits higher in frame (farther) than audience
    y_split = None
    if len(audience_feet):
        y_split = float(np.percentile(audience_feet[:, 1], 10))  # top of the seat block

    # --- box-occupancy heatmaps per class (whole box, so no frame-edge clipping)
    stage_heat = np.zeros((H, W), np.float32)
    aud_heat = np.zeros((H, W), np.float32)
    for f in d["frames"]:
        for p in f["people"]:
            tid = p["id"]
            x1, y1, x2, y2 = p["box"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            if tid in stage_tracks:
                stage_heat[y1:y2, x1:x2] += 1.0
            elif tid in audience_tracks:
                aud_heat[y1:y2, x1:x2] += 1.0

    def norm(h):
        m = h.max()
        return h / m if m > 0 else h

    regions = {
        "video": {"width": W, "height": H},
        "method": "per-track behavioral classification + box-occupancy heatmap",
        "audience_tracks": sorted(audience_tracks),
        "stage_tracks": sorted(stage_tracks),
        "counts": {"audience_detections": int((aud_heat > 0).any() and len(audience_feet)),
                   "standing_detections": len(stage_feet)},
    }
    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    json.dump(regions, open(args.json, "w"), indent=2)

    # ---- overlay: blend green(stage) + blue(audience) occupancy over the frame
    if args.bg and os.path.exists(args.bg):
        img = cv2.imread(args.bg)
        img = cv2.resize(img, (W, H)).astype(np.float32)
    else:
        img = np.full((H, W, 3), 40, np.float32)

    sh, ah = norm(stage_heat), norm(aud_heat)
    tint = np.zeros_like(img)
    tint[..., 1] = sh * 255          # green channel = stage
    tint[..., 0] = ah * 255          # blue channel = audience
    mask = np.maximum(sh, ah)[..., None]
    img = img * (1 - 0.55 * mask) + tint * (0.55 * mask)
    img = img.astype(np.uint8)

    legend = [("STAGE occupancy (presenter tracks)", (60, 220, 60)),
              ("AUDIENCE occupancy (seated tracks)", (255, 150, 50))]
    for i, (txt, col) in enumerate(legend):
        y = 36 + i * 34
        cv2.rectangle(img, (12, y - 20), (36, y - 2), col, -1)
        cv2.putText(img, txt, (44, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(args.output, img)
    print(f"[scene_map] audience seats={len(audience_feet)} tracks={sorted(audience_tracks)}")
    print(f"[scene_map] stage points={len(stage_feet)} tracks={sorted(stage_tracks)}")
    print(f"[scene_map] y_split={y_split}")
    print(f"[scene_map] wrote {args.output} and {args.json}")


if __name__ == "__main__":
    main()
