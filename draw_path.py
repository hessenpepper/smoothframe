#!/usr/bin/env python3
"""
Preview a stage-2 camera path. Two modes:

  overlay (default): draw the crop rectangle + crop center + instructor aim
      point on the FULL frame, so you can see when/how the camera pans.
  --crop-out: render the actual cropped+scaled output (a stage-3 preview).

Render a window with --start-frame/--nframes to iterate fast.

Example (overlay of the far-left excursion ~t=1400s):
    python draw_path.py data/camerapath_v2_22-32.json --pose data/pose_v2_22-32.json \
        --start-frame 41700 --nframes 2400 -o data/path_preview.mp4
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Preview a stage-2 camera path")
    ap.add_argument("camerapath_json")
    ap.add_argument("--pose", default=None, help="pose JSON, to also draw the aim point")
    ap.add_argument("-o", "--output", default="data/path_preview.mp4")
    ap.add_argument("--video", default=None)
    ap.add_argument("--start-frame", type=int, default=None)
    ap.add_argument("--nframes", type=int, default=None)
    ap.add_argument("--crop-out", action="store_true", help="render the actual cropped output")
    args = ap.parse_args()

    cp = json.load(open(args.camerapath_json))
    video_path = args.video or cp["source"]["path"]
    if not os.path.exists(video_path):
        sys.exit(f"source video not found: {video_path} (use --video)")

    fps = cp["source"]["fps"]
    W, H = cp["source"]["width"], cp["source"]["height"]
    cw, ch = cp["output"]["width"], cp["output"]["height"]
    crop_by = {c["frame"]: c["crop"] for c in cp["frames"]}
    cp_frames = sorted(crop_by)

    # optional aim point per frame
    aim = {}
    if args.pose:
        from plot_target import interpolated_target
        d = json.load(open(args.pose))
        f2, ax, ay = interpolated_target(d, max_bridge=cp["params"].get("max_bridge", 20))
        for fr, x, y in zip(f2, ax, ay):
            if not np.isnan(x):
                aim[int(fr)] = (int(x), int(y))

    start = args.start_frame if args.start_frame is not None else cp_frames[0]
    end = (start + args.nframes) if args.nframes is not None else cp_frames[-1] + 1

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    size = (cw, ch) if args.crop_out else (W, H)
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    YELLOW, WHITE, RED = (40, 220, 240), (255, 255, 255), (40, 40, 230)
    prev_crop = None
    written = 0
    while True:
        idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        ok, frame = cap.read()
        if not ok or idx >= end:
            break
        crop = crop_by.get(idx)
        if crop is None:
            continue
        x, y, w, h = crop

        if args.crop_out:
            sub = frame[y:y + h, x:x + w]
            out.write(sub if sub.shape[:2] == (ch, cw) else cv2.resize(sub, (cw, ch)))
            written += 1
            continue

        # ---- overlay mode ----
        panning = prev_crop is not None and (abs(x - prev_crop[0]) + abs(y - prev_crop[1]) > 0.5)
        prev_crop = crop
        cv2.rectangle(frame, (x, y), (x + w, y + h), YELLOW, 3)
        ccx, ccy = x + w // 2, y + h // 2
        cv2.drawMarker(frame, (ccx, ccy), WHITE, cv2.MARKER_CROSS, 30, 2)
        if idx in aim:
            ax_, ay_ = aim[idx]
            cv2.circle(frame, (ax_, ay_), 8, RED, -1)
            cv2.line(frame, (ccx, ccy), (ax_, ay_), RED, 1)  # center->aim offset
        hud = f"t={idx/fps:6.1f}s  crop x={x}  {'PANNING' if panning else 'hold'}"
        cv2.putText(frame, hud, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(frame, hud, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (40, 220, 240) if panning else (255, 255, 255), 2, cv2.LINE_AA)
        out.write(frame)
        written += 1

    cap.release()
    out.release()
    print(f"[draw_path] wrote {args.output}  ({written} frames, {'crop' if args.crop_out else 'overlay'})")


if __name__ == "__main__":
    main()
