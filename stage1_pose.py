#!/usr/bin/env python3
"""
Stage 1 (pose variant) — detect people AND derive posture/facing signals.

Same contract as stage1_detect.py (raw, unfiltered, one record per sampled
frame, stable track ids) but uses a YOLO-pose model so each person also
carries attributes derived from body keypoints:

    posture           "standing" | "sitting" | "unknown"
    face_visible      bool  — is the face turned toward the camera
    face_score        float — mean confidence of nose+eyes keypoints
    full_body_visible bool  — are the legs/ankles visible (not occluded)

These are SIGNALS, not decisions — stage 2 combines them (+ motion + dwell)
to separate presenter from seated audience.

Example:
    python stage1_pose.py source-videos/video_1.mp4 \
        --start 300 --duration 300 -o data/pose_5min.json --viz data/pose_viz.mp4
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

from stage1_detect import iomin, merge_contained, pick_device

# COCO-17 keypoint indices (Ultralytics pose order)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK = 15, 16


def _angle(a, b, c):
    """Interior angle at point b (degrees), for vectors b->a and b->c."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return None
    cosv = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cosv))


def head_shoulders_box(kp, kp_thresh, W, H):
    """Head-and-shoulders box from keypoints, for the stage-2 crop aim point.

    Sides come from the ears+shoulders (shoulders are widest); the bottom is
    the shoulder line; the top is ESTIMATED — there's no crown keypoint, so we
    extend above the topmost visible head point by a fraction of the
    eyes->shoulder span. Works for turned-away people too (ears+shoulders
    usually survive when the face doesn't). Returns [x1,y1,x2,y2] or None."""
    head = [(kp[i, 0], kp[i, 1]) for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)
            if kp[i, 2] >= kp_thresh]
    sh = [(kp[i, 0], kp[i, 1]) for i in (L_SHO, R_SHO) if kp[i, 2] >= kp_thresh]
    if not sh or not head:
        return None
    xs = [p[0] for p in head + sh]
    x1, x2 = min(xs), max(xs)
    sh_y = sum(p[1] for p in sh) / len(sh)
    head_top = min(p[1] for p in head)          # topmost visible head point
    span = sh_y - head_top                        # eyes/ears -> shoulder height
    if span <= 0:
        span = (x2 - x1) or 1.0                   # degenerate fallback
    top = head_top - 0.7 * span                   # extend up to the crown
    bottom = sh_y + 0.25 * span                    # a little below the shoulders
    padx = 0.15 * (x2 - x1) if x2 > x1 else 0.3 * span
    x1, x2 = x1 - padx, x2 + padx
    x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W, x2))
    top = max(0, min(H - 1, top)); bottom = max(0, min(H, bottom))
    if x2 <= x1 or bottom <= top:
        return None
    return [int(x1), int(top), int(x2), int(bottom)]


def analyze_pose(kp, kp_thresh=0.5):
    """kp: (17,3) array of x,y,conf. Returns posture/face attributes."""
    def ok(i):
        return kp[i, 2] >= kp_thresh

    def pt(i):
        return (float(kp[i, 0]), float(kp[i, 1]))

    # --- face toward camera: nose + both eyes are front-of-face points
    #     (ears alone can be seen from the side/back, so exclude them here)
    front = [kp[i, 2] for i in (NOSE, L_EYE, R_EYE)]
    face_score = float(np.mean(front))
    face_visible = face_score >= kp_thresh

    # --- full body visible: at least one leg's knee+ankle are confident
    full_body_visible = (ok(L_KNEE) and ok(L_ANK)) or (ok(R_KNEE) and ok(R_ANK))

    # --- posture from knee angle (hip-knee-ankle). straight leg -> standing,
    #     bent ~90 -> sitting. only decidable when a full leg is visible.
    angles = []
    for hip, knee, ank in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
        if ok(hip) and ok(knee) and ok(ank):
            a = _angle(pt(hip), pt(knee), pt(ank))
            if a is not None:
                angles.append(a)
    if angles:
        knee_angle = sum(angles) / len(angles)
        if knee_angle >= 150:
            posture = "standing"
        elif knee_angle <= 120:
            posture = "sitting"
        else:
            posture = "unknown"
    else:
        # legs not visible (e.g. seated behind a desk) — can't tell from knees
        posture = "unknown"

    return {
        "posture": posture,
        "face_visible": bool(face_visible),
        "face_score": round(face_score, 3),
        "full_body_visible": bool(full_body_visible),
    }


def main():
    ap = argparse.ArgumentParser(description="Stage 1 pose: people + posture/facing -> JSON")
    ap.add_argument("video")
    ap.add_argument("-o", "--output", default="data/pose.json")
    ap.add_argument("--model", default="yolo11n-pose.pt", help="YOLO-pose weights")
    ap.add_argument("--detect-every", type=int, default=5)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--iomin", type=float, default=0.7)
    ap.add_argument("--kp-thresh", type=float, default=0.5, help="min keypoint confidence")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--tracker", default="botsort.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--keypoints", action="store_true", help="also store raw keypoints")
    ap.add_argument("--viz", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.video):
        sys.exit(f"video not found: {args.video}")

    from ultralytics import YOLO

    device = args.device or pick_device()
    print(f"[pose] device={device} model={args.model} detect_every={args.detect_every}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(round(args.start * fps))
    end_frame = (min(total_frames, start_frame + int(round(args.duration * fps)))
                 if args.duration is not None else total_frames)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    model = YOLO(args.model)

    writer = None
    if args.viz:
        os.makedirs(os.path.dirname(args.viz) or ".", exist_ok=True)
        writer = cv2.VideoWriter(args.viz, cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / args.detect_every, (width, height))

    frames_out = []
    processed = dropped_total = 0
    t0 = time.time()

    while True:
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
            kpts = (res.keypoints.data.cpu().numpy() if res.keypoints is not None
                    else [None] * len(xyxy))
            for (x1, y1, x2, y2), c, tid, kp in zip(xyxy, confs, ids, kpts):
                rec = {
                    "id": int(tid) if tid is not None else None,
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "conf": round(float(c), 3),
                }
                if kp is not None:
                    rec.update(analyze_pose(kp, args.kp_thresh))
                    rec["head_box"] = head_shoulders_box(kp, args.kp_thresh, width, height)
                    if args.keypoints:
                        rec["kp"] = [[round(float(x), 1), round(float(y), 1),
                                      round(float(cf), 3)] for x, y, cf in kp]
                people.append(rec)

        people, dropped = merge_contained(people, args.iomin)
        dropped_total += dropped

        frames_out.append({"frame": idx, "t": round(idx / fps, 3), "people": people})
        processed += 1
        if writer is not None:
            writer.write(res.plot())
        if processed % 100 == 0:
            pct = 100.0 * (idx - start_frame) / max(1, end_frame - start_frame)
            print(f"[pose] frame {idx} ({pct:4.1f}%) {processed} proc "
                  f"{processed/(time.time()-t0):.1f} fps", flush=True)

    cap.release()
    if writer is not None:
        writer.release()

    # quick separation report: standing-vs-sitting and face-visible tallies
    n_people = sum(len(f["people"]) for f in frames_out)
    posture_ct = {"standing": 0, "sitting": 0, "unknown": 0}
    face_ct = {"visible": 0, "hidden": 0}
    for f in frames_out:
        for p in f["people"]:
            posture_ct[p.get("posture", "unknown")] += 1
            face_ct["visible" if p.get("face_visible") else "hidden"] += 1
    track_ids = sorted({p["id"] for f in frames_out for p in f["people"] if p["id"] is not None})

    out = {
        "video": {"path": os.path.abspath(args.video), "width": width, "height": height,
                  "fps": round(fps, 6), "frame_count": total_frames},
        "params": {"model": args.model, "detect_every": args.detect_every,
                   "conf": args.conf, "iou": args.iou, "iomin": args.iomin,
                   "kp_thresh": args.kp_thresh, "imgsz": args.imgsz,
                   "tracker": args.tracker, "start_frame": start_frame,
                   "end_frame": end_frame, "device": device},
        "summary": {"frames_processed": processed, "detections": n_people,
                    "unique_track_ids": len(track_ids),
                    "contained_boxes_dropped": dropped_total,
                    "posture": posture_ct, "face": face_ct},
        "frames": frames_out,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f)

    dt = time.time() - t0
    print(f"[pose] done: {processed} frames, {n_people} detections, {len(track_ids)} ids "
          f"in {dt:.1f}s ({processed/max(dt,1e-6):.1f} fps)")
    print(f"[pose] posture {posture_ct}  face {face_ct}")
    print(f"[pose] wrote {args.output}")


if __name__ == "__main__":
    main()
