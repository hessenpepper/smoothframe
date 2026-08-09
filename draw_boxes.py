#!/usr/bin/env python3
"""
Debug viz — render bounding boxes from a stage-1 detections.json onto the
source video. Reads ONLY the JSON (not the model), so it doubles as a check
that the saved data is complete.

Detections exist only on sampled frames (every `detect_every`). For the
in-between frames we hold the most recent detection forward until the next
sample, so boxes don't flicker — a preview of the interpolation stage 2 will
do properly.

Example:
    python draw_boxes.py data/detections_test.json -o data/boxes.mp4
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np


def color_for(tid):
    """Stable, well-spread BGR color per track id."""
    if tid is None:
        return (160, 160, 160)
    hue = (int(tid) * 47) % 180  # hue in OpenCV's 0-179 range
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = (int(x) for x in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    return (b, g, r)


def main():
    ap = argparse.ArgumentParser(description="Draw stage-1 boxes onto the source video")
    ap.add_argument("detections", help="detections.json from stage 1")
    ap.add_argument("-o", "--output", default="data/boxes.mp4", help="output mp4")
    ap.add_argument("--video", default=None,
                    help="source video (default: path recorded in the JSON)")
    ap.add_argument("--thickness", type=int, default=3)
    ap.add_argument("--color-face", action="store_true",
                    help="color by face visibility (green=face, gray=no face) and "
                         "show posture/face attributes if present")
    args = ap.parse_args()

    d = json.load(open(args.detections))
    video_path = args.video or d["video"]["path"]
    if not os.path.exists(video_path):
        sys.exit(f"source video not found: {video_path}\n(use --video to point at it)")

    fps = d["video"]["fps"]
    W, H = d["video"]["width"], d["video"]["height"]
    detect_every = d["params"].get("detect_every", 1)
    start_frame = d["params"].get("start_frame", 0)
    end_frame = d["params"].get("end_frame", d["video"]["frame_count"])

    # frame index -> people, for O(1) lookup while scanning the segment
    by_frame = {f["frame"]: f["people"] for f in d["frames"]}
    sampled = sorted(by_frame)

    cap = cv2.VideoCapture(video_path)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps, (W, H))

    import bisect
    written = 0
    while True:
        idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        ok, frame = cap.read()
        if not ok or idx >= end_frame:
            break

        # most recent sampled frame at or before idx, still "fresh" (within the gap)
        people = None
        pos = bisect.bisect_right(sampled, idx) - 1
        if pos >= 0 and idx - sampled[pos] < detect_every:
            people = by_frame[sampled[pos]]

        if people:
            for p in people:
                x1, y1, x2, y2 = p["box"]
                if args.color_face and "face_visible" in p:
                    col = (60, 200, 60) if p["face_visible"] else (150, 150, 150)
                else:
                    col = color_for(p["id"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, args.thickness)
                label = (f"id:{p['id']} " if p["id"] is not None else "") + f"{p['conf']:.2f}"
                if args.color_face and "posture" in p:
                    face = "F" if p.get("face_visible") else "-"
                    post = {"standing": "ST", "sitting": "SI", "unknown": "?"}.get(p["posture"], "?")
                    label = f"id:{p['id']} {face}/{post}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), col, -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # count of people currently shown, top-left
        n = len(people) if people else 0
        cv2.putText(frame, f"frame {idx}  t={idx/fps:5.1f}s  people={n}",
                    (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, f"frame {idx}  t={idx/fps:5.1f}s  people={n}",
                    (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame)
        written += 1

    cap.release()
    out.release()
    print(f"[draw_boxes] wrote {args.output}  ({written} frames @ {fps} fps)")


if __name__ == "__main__":
    main()
