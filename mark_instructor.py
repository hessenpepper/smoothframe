#!/usr/bin/env python3
"""
Render a clip that boxes ONLY the instructor, as identified by our per-track
behavioral classifier (scene_map.classify_tracks): the presenter roams and
stands, the audience sits. Instructor tracks are drawn green + labeled;
audience is drawn faint (or hidden).

Because the classifier uses each track's whole-clip behavior, this is the
offline / look-ahead advantage in action — a track is known to be the
instructor even in frames where they're momentarily still.

Example:
    python mark_instructor.py data/pose_v2_5min.json -o data/instructor_v2.mp4
"""
import argparse
import bisect
import json
import os
import sys

import cv2

from scene_map import classify_tracks


def main():
    ap = argparse.ArgumentParser(description="Box the instructor identified by the classifier")
    ap.add_argument("pose_json")
    ap.add_argument("-o", "--output", default="data/instructor.mp4")
    ap.add_argument("--video", default=None, help="source video (default: path in JSON)")
    ap.add_argument("--hide-audience", action="store_true", help="draw only the instructor")
    ap.add_argument("--min-span", type=float, default=8.0)
    ap.add_argument("--stand-tol", type=float, default=0.05)
    ap.add_argument("--static-cx", type=float, default=40.0)
    ap.add_argument("--min-stand-seconds", type=float, default=3.0,
                    help="a track must stand this long to count as instructor")
    args = ap.parse_args()

    d = json.load(open(args.pose_json))
    video_path = args.video or d["video"]["path"]
    if not os.path.exists(video_path):
        sys.exit(f"source video not found: {video_path} (use --video)")

    _, stage_tracks, _ = classify_tracks(d, args.min_span, args.stand_tol,
                                         args.static_cx, args.min_stand_seconds)
    stage = set(stage_tracks)
    print(f"[mark] instructor tracks: {sorted(stage)}")

    fps = d["video"]["fps"]
    W, H = d["video"]["width"], d["video"]["height"]
    detect_every = d["params"].get("detect_every", 1)
    start_frame = d["params"].get("start_frame", 0)
    end_frame = d["params"].get("end_frame", d["video"]["frame_count"])

    by_frame = {f["frame"]: f["people"] for f in d["frames"]}
    sampled = sorted(by_frame)

    cap = cv2.VideoCapture(video_path)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    GREEN, GRAY = (60, 200, 60), (140, 140, 140)
    CYAN, RED = (230, 200, 40), (40, 40, 230)
    written = instr_frames = 0
    while True:
        idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        ok, frame = cap.read()
        if not ok or idx >= end_frame:
            break

        people = None
        pos = bisect.bisect_right(sampled, idx) - 1
        if pos >= 0 and idx - sampled[pos] < detect_every:
            people = by_frame[sampled[pos]]

        has_instr = False
        if people:
            # audience first (so instructor draws on top)
            if not args.hide_audience:
                for p in people:
                    if p["id"] not in stage:
                        x1, y1, x2, y2 = p["box"]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), GRAY, 1)
            for p in people:
                if p["id"] in stage:
                    has_instr = True
                    x1, y1, x2, y2 = p["box"]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
                    # head-and-shoulders box (cyan) + its center = stage-2 aim point (red)
                    hb = p.get("head_box")
                    if hb:
                        hx1, hy1, hx2, hy2 = hb
                        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), CYAN, 3)
                        cx, cy = (hx1 + hx2) // 2, (hy1 + hy2) // 2
                        cv2.drawMarker(frame, (cx, cy), RED, cv2.MARKER_CROSS, 26, 3)
                        cv2.circle(frame, (cx, cy), 6, RED, -1)
                    label = f"INSTRUCTOR  id:{p['id']}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 10, y1), GREEN, -1)
                    cv2.putText(frame, label, (x1 + 5, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        instr_frames += 1 if has_instr else 0
        hud = f"t={idx/fps:6.1f}s   instructor: {'YES' if has_instr else '--'}"
        cv2.putText(frame, hud, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, hud, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (60, 220, 60) if has_instr else (255, 255, 255), 2, cv2.LINE_AA)
        out.write(frame)
        written += 1

    cap.release()
    out.release()
    print(f"[mark] wrote {args.output}  ({written} frames, instructor visible in "
          f"{instr_frames} = {100*instr_frames/max(written,1):.0f}%)")


if __name__ == "__main__":
    main()
