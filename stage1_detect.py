#!/usr/bin/env python3
"""
Stage 1 — Detect people and dump bounding boxes to JSON.

Reads a fixed-camera video, runs YOLO person detection + tracking on a
sampled subset of frames, and writes an unfiltered record of every person
and every track id to detections.json. No decisions are made here (no dwell
filtering, no subject selection) — stage 1 only records the raw truth.

Segment mode (--start / --duration) lets you iterate on a short clip.

Examples:
    # 90-second clip starting at 10:00, detect every 5th frame
    python stage1_detect.py source-videos/video_1.mp4 \
        --start 600 --duration 90 -o data/detections.json --viz data/viz1.mp4

    # whole video (slow)
    python stage1_detect.py source-videos/video_1.mp4 -o data/detections.json
"""
import argparse
import json
import os
import sys
import time

import cv2


def iomin(a, b):
    """Intersection over the *smaller* box area — catches nested duplicates
    that IoU misses (a tight box wholly inside a larger one)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    smaller = min(area_a, area_b)
    return inter / smaller if smaller > 0 else 0.0


def merge_contained(people, thresh):
    """Drop any box that is >= `thresh` contained in a higher-confidence box.
    Returns (kept, n_dropped). `people` need not be pre-sorted."""
    if thresh <= 0 or len(people) < 2:
        return people, 0
    ordered = sorted(people, key=lambda p: p["conf"], reverse=True)
    kept = []
    for p in ordered:
        if any(iomin(p["box"], k["box"]) >= thresh for k in kept):
            continue
        kept.append(p)
    return kept, len(people) - len(kept)


def pick_device():
    """Prefer Apple-Silicon GPU (MPS), then CUDA, else CPU."""
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description="Stage 1: detect people -> detections.json")
    ap.add_argument("video", help="input video path")
    ap.add_argument("-o", "--output", default="data/detections.json", help="output JSON path")
    ap.add_argument("--model", default="yolo11n.pt", help="YOLO weights (n/s/m; auto-downloads)")
    ap.add_argument("--detect-every", type=int, default=5,
                    help="run detection every Nth frame (1 = every frame)")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds to process from --start (default: to end)")
    ap.add_argument("--conf", type=float, default=0.4, help="min detection confidence")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold (lower = merge more)")
    ap.add_argument("--iomin", type=float, default=0.7,
                    help="drop a box this fraction contained in a higher-conf box (0 = off)")
    ap.add_argument("--imgsz", type=int, default=960, help="inference image size")
    ap.add_argument("--tracker", default="botsort.yaml",
                    help="ultralytics tracker cfg (botsort.yaml or bytetrack.yaml)")
    ap.add_argument("--device", default=None, help="mps|cuda|cpu (default: auto)")
    ap.add_argument("--viz", default=None, help="optional path to write an annotated mp4")
    args = ap.parse_args()

    if not os.path.exists(args.video):
        sys.exit(f"video not found: {args.video}")

    from ultralytics import YOLO

    device = args.device or pick_device()
    print(f"[stage1] device={device} model={args.model} detect_every={args.detect_every}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(round(args.start * fps))
    if args.duration is not None:
        end_frame = min(total_frames, start_frame + int(round(args.duration * fps)))
    else:
        end_frame = total_frames

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    model = YOLO(args.model)

    writer = None
    if args.viz:
        os.makedirs(os.path.dirname(args.viz) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        # viz plays back only the processed frames, at the reduced effective fps
        writer = cv2.VideoWriter(args.viz, fourcc, fps / args.detect_every, (width, height))

    frames_out = []
    processed = 0
    dropped_total = 0
    t0 = time.time()

    while True:
        # authoritative source frame index for this grab (survives inaccurate seeks)
        idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        ok, frame = cap.read()
        if not ok or idx >= end_frame:
            break
        if (idx - start_frame) % args.detect_every != 0:
            continue

        res = model.track(
            frame, persist=True, classes=[0], conf=args.conf, iou=args.iou,
            imgsz=args.imgsz, device=device, tracker=args.tracker, verbose=False,
        )[0]

        people = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            ids = (res.boxes.id.cpu().numpy() if res.boxes.id is not None
                   else [None] * len(xyxy))
            for (x1, y1, x2, y2), c, tid in zip(xyxy, confs, ids):
                people.append({
                    "id": int(tid) if tid is not None else None,
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "conf": round(float(c), 3),
                })

        # drop nested duplicate boxes NMS can't catch (upper-body inside full-body)
        people, dropped = merge_contained(people, args.iomin)
        dropped_total += dropped

        frames_out.append({"frame": idx, "t": round(idx / fps, 3), "people": people})
        processed += 1

        if writer is not None:
            writer.write(res.plot())

        if processed % 50 == 0:
            span = max(1, end_frame - start_frame)
            pct = 100.0 * (idx - start_frame) / span
            print(f"[stage1] frame {idx}  ({pct:4.1f}%)  {processed} processed  "
                  f"{processed / (time.time() - t0):.1f} fps", flush=True)

    cap.release()
    if writer is not None:
        writer.release()

    n_people = sum(len(f["people"]) for f in frames_out)
    track_ids = sorted({p["id"] for f in frames_out for p in f["people"] if p["id"] is not None})

    out = {
        "video": {
            "path": os.path.abspath(args.video),
            "width": width, "height": height, "fps": round(fps, 6),
            "frame_count": total_frames,
        },
        "params": {
            "model": args.model, "detect_every": args.detect_every,
            "conf": args.conf, "iou": args.iou, "iomin": args.iomin,
            "imgsz": args.imgsz, "tracker": args.tracker,
            "start_frame": start_frame, "end_frame": end_frame, "device": device,
        },
        "summary": {
            "frames_processed": processed,
            "detections": n_people,
            "unique_track_ids": len(track_ids),
            "contained_boxes_dropped": dropped_total,
        },
        "frames": frames_out,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f)

    dt = time.time() - t0
    print(f"[stage1] done: {processed} frames, {n_people} detections, "
          f"{len(track_ids)} track ids in {dt:.1f}s ({processed/max(dt,1e-6):.1f} fps)")
    print(f"[stage1] wrote {args.output}" + (f" and {args.viz}" if args.viz else ""))


if __name__ == "__main__":
    main()
