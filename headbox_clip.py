#!/usr/bin/env python3
"""
Render a clip showing ONLY the instructor's head_box, with the position
INTERPOLATED on the frames we didn't detect (detection runs every
`detect_every` frames; here we lerp the box between known samples so it
glides instead of stepping). A preview of the smoothing stage 2 will do.

The instructor may span several track ids (fragments); we take, per sampled
frame, the largest instructor head_box, then interpolate across the gaps
(up to `--max-bridge` frames — bigger gaps are treated as 'absent').

Example:
    python headbox_clip.py data/pose_v2_5min.json -o data/headbox_only.mp4
"""
import argparse
import bisect
import json
import os
import sys

import cv2

from scene_map import classify_tracks


def lerp_box(b0, b1, a):
    return [b0[i] + (b1[i] - b0[i]) * a for i in range(4)]


def main():
    ap = argparse.ArgumentParser(description="Head_box-only clip with interpolation")
    ap.add_argument("pose_json")
    ap.add_argument("-o", "--output", default="data/headbox_only.mp4")
    ap.add_argument("--video", default=None)
    ap.add_argument("--max-bridge", type=int, default=20,
                    help="max frame gap to interpolate across (else: no box)")
    ap.add_argument("--no-fill", action="store_true", help="outline only, no tint")
    args = ap.parse_args()

    d = json.load(open(args.pose_json))
    video_path = args.video or d["video"]["path"]
    if not os.path.exists(video_path):
        sys.exit(f"source video not found: {video_path} (use --video)")

    _, stage_tracks, _ = classify_tracks(d)
    stage = set(stage_tracks)
    print(f"[headbox] instructor tracks: {sorted(stage)}")

    fps = d["video"]["fps"]
    W, H = d["video"]["width"], d["video"]["height"]
    start_frame = d["params"].get("start_frame", 0)
    end_frame = d["params"].get("end_frame", d["video"]["frame_count"])

    # sparse observations: per sampled frame, the largest instructor head_box
    obs_frames, obs_boxes = [], []
    for f in d["frames"]:
        best = None
        for p in f["people"]:
            if p["id"] in stage and p.get("head_box"):
                hb = p["head_box"]
                area = (hb[2] - hb[0]) * (hb[3] - hb[1])
                if best is None or area > best[1]:
                    best = (hb, area)
        if best is not None:
            obs_frames.append(f["frame"])
            obs_boxes.append(best[0])
    print(f"[headbox] {len(obs_frames)} instructor observations to interpolate between")

    cap = cv2.VideoCapture(video_path)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    CYAN, RED = (230, 200, 40), (40, 40, 230)
    written = shown = interp = 0
    while True:
        idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        ok, frame = cap.read()
        if not ok or idx >= end_frame:
            break

        box = None
        pos = bisect.bisect_left(obs_frames, idx)
        if pos < len(obs_frames) and obs_frames[pos] == idx:
            box = obs_boxes[pos]                       # exact sample
        elif 0 < pos < len(obs_frames):
            f0, f1 = obs_frames[pos - 1], obs_frames[pos]
            if f1 - f0 <= args.max_bridge:
                a = (idx - f0) / (f1 - f0)
                box = lerp_box(obs_boxes[pos - 1], obs_boxes[pos], a)  # interpolate
                interp += 1

        if box is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            if not args.no_fill:
                ov = frame.copy()
                cv2.rectangle(ov, (x1, y1), (x2, y2), CYAN, -1)
                frame = cv2.addWeighted(ov, 0.18, frame, 0.82, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), CYAN, 3)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.drawMarker(frame, (cx, cy), RED, cv2.MARKER_CROSS, 26, 3)
            cv2.circle(frame, (cx, cy), 6, RED, -1)
            shown += 1

        cv2.putText(frame, f"t={idx/fps:6.1f}s", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, f"t={idx/fps:6.1f}s", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        out.write(frame)
        written += 1

    cap.release()
    out.release()
    print(f"[headbox] wrote {args.output}  ({written} frames; head_box shown in {shown} "
          f"= {100*shown/max(written,1):.0f}%, of which {interp} interpolated)")


if __name__ == "__main__":
    main()
