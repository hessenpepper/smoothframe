# ePTZ — Electronic Pan-Tilt-Zoom (auto-crop from a fixed camera)

## What this project is
Take a video from a **fixed-position camera** (lecture/classroom footage),
detect people, decide a moving crop that follows the subject like a camera
operator, and render a cropped output file. This is **ePTZ** (electronic
pan-tilt-zoom) done in software.

## Read this first on a new session
1. **This CLAUDE.md** (auto-loaded) — architecture, decisions, findings, status.
2. Only then open the specific script or `data/` artifact the task needs.
   Don't re-run detection to "see the data" — the JSONs in `data/` are cached.
3. Don't re-extract or re-probe the source videos; their metadata is below.

## Three-stage architecture (offline, look-ahead by design)
The whole approach is **offline batch**, which is the core advantage: stage 2
has the *entire* detection timeline, so it can anticipate movement and make
decisions a live system never could (ignore a walk-through before it happens,
stitch a fragmented subject, ease into a reveal).

```
Stage 1  video  -> detections JSON      (detect people + pose signals)      [BUILT]
Stage 2  JSON   -> camerapath JSON      (classify, aim, smooth, look-ahead)  [BUILT + TUNED]
Stage 3  path + video -> output.mp4     (crop + encode + remux audio)        [WORKS; not yet a script]
```
Design principle: **stage 1 records signals and makes NO decisions**; all
intelligence (who to frame, how to move) lives in stage 2. The JSON between
stages is inspectable/cacheable so stage 2 (the part we tune most) re-runs in
seconds without touching video or GPU.

## Environment
- **venv on system Python 3.9.6** at `./venv/` — created with `/usr/bin/python3`.
  IMPORTANT: the pyenv `3.10.0` is BROKEN (missing `libintl.8.dylib` from a
  homebrew gettext upgrade); do not use it. Run everything via `./venv/bin/python`.
- Installed: `ultralytics` 8.4.90, `torch` 2.8 (**MPS/Apple-GPU available**),
  `opencv-python`, `numpy`, `lap`. See `requirements.txt`.
- **ffmpeg 8.1.2** + ffprobe on PATH (`/opt/homebrew/bin`).
- Weights auto-downloaded to project root: `yolo11n.pt`, `yolo11n-pose.pt`.
- Throughput on MPS ~24–28 fps on the sampled (every-5) frames — a 5-min clip
  is ~65–75s. Detection is the only slow part; stages 2/3 are cheap.

## Source videos (do NOT re-probe)
`source-videos/video_1.mp4`, `source-videos/video_2.mp4` — both **1920×1080,
30 fps, ~80 min (≈144000 frames)**, H.264. Two DIFFERENT rooms:
- **video_1** = classroom, instructor often behind/near a podium at left, roams
  the front; his legs are often occluded so he **fragments into many track ids**.
- **video_2** = different classroom, instructor stands fully visible center-front
  (stays one stable track); arrival period has students walking in.

## Scripts (all take `--help`)
- **stage1_detect.py** — video → detections JSON (person boxes + track ids only).
  Segment mode `--start/--duration`. Dedup knobs: `--conf 0.4`, `--iou 0.5`,
  `--iomin 0.7` (IoMin containment merge for nested duplicate boxes). `--viz`.
- **stage1_pose.py** — same, but YOLO-**pose**; adds per-person attributes:
  `posture` (standing/sitting/unknown), `face_visible`+`face_score`,
  `full_body_visible`, and **`head_box`** [x1,y1,x2,y2] (head-and-shoulders box
  derived from keypoints; null when too occluded). `--keypoints` also stores raw
  keypoints. **This is the stage-1 we use going forward.**
  - **`head_box` center = the stage-2 crop AIM POINT** (deliberately NOT the
    full-body box center, which sags to the torso/legs and makes the crop bob).
    Top edge is estimated (no crown keypoint) — extends above the eyes by 0.7×
    the eyes→shoulder span. Populated on ~99.9% of detections.
- **draw_boxes.py** — JSON → overlay video (reads only the JSON; proves the data
  contract is complete). `--color-face` colors green=facing / gray=turned-away
  and shows posture/face tags.
- **scene_map.py** — derives STAGE vs AUDIENCE from a pose JSON and renders a
  box-occupancy heatmap. Exposes **`classify_tracks()`** — the shared
  presenter/audience classifier (see below). Reusable per-camera calibration.
- **mark_instructor.py** — pose JSON → clip with ONLY the instructor boxed
  (green "INSTRUCTOR"), audience faint gray. Uses `classify_tracks()`.
- **plot_target.py** — plots the interpolated instructor aim path (x/y vs frame).
  Its **`interpolated_target(d)`** → per-frame (cx,cy) aim is a STAGE-2 primitive.
- **headbox_clip.py** — clip showing ONLY the instructor head_box, position
  interpolated across undetected frames (raw, no smoothing).
- **stage2_plan.py** — STAGE 2: aim path → `camerapath.json` (one crop per frame).
  Virtual-operator model: zero-lag pre-smooth → transient-suppression →
  **hysteresis follow with RE-CENTERING** (trigger when subject leaves the
  DEADZONE; once moving, pan until subject is within `settle_frac`*deadzone of
  CENTER, not just to the deadzone edge — avoids edge-chatter/micro-pans as the
  subject turns) → **acceleration-limited trapezoidal** follow: velocity may
  change by at most max_accel/frame in EITHER direction (symmetric ease-in ==
  ease-out, so pan ONSETS are as soft as stops), + stopping-distance velocity cap
  (v <= sqrt(2*a*err)) for no overshoot. `--smooth-time` = ramp time 0->max_speed
  (derives max_accel = max_speed/(smooth_time*fps)); `--max-speed` caps cruise.
  (Was SmoothDamp, which accelerated hardest at the START — replaced for symmetry.)
  **LOOK-AHEAD** (`--lookahead` s, offline anticipation): aims at the target
  `lookahead`s in the FUTURE (time-shift of the smoothed aim), so pans start
  EARLY and the subject gets lead room in the direction of travel. Big win —
  camera is already moving when a fast walk happens, so the subject never drifts
  to the edge: min margin 122→163px at just 0.3s (plateaus after); worst-case
  head offset during walks 112→90px. Lets us keep soft symmetric motion AND
  regain margin. Fixed crop (default 1280x720). Reports % moving + pan range.
- **plot_accel.py** — camera velocity + acceleration (x) from a camerapath;
  reports peak |v| and peak |a|. Smoothness diagnostic (run before/after tuning).
- **plot_regions.py** — two shaded x-extent bands (camera frame vs head_box)
  = containment/margin check; prints min head margin, flags HEAD CLIPPED.
- **draw_path.py** — preview a camerapath: `overlay` (crop rect + aim on full
  frame) or `--crop-out` (actual cropped+scaled output = stage-3 preview).
  `--start-frame/--nframes` to render a window.

## The instructor classifier (`scene_map.classify_tracks`) — validated
Per-**track** behavioral classification (per-detection signals are too noisy —
students turn heads / stand briefly). Aggregate each track's whole life, then:
- **audience** = long dwell + static (`cx_std` small) + essentially never
  standing. (Face is intentionally ignored: side-seated students face the camera.)
- **instructor/stage** = stands for **≥ `min_stand_seconds` (default 3s)** — NOT
  merely "ever standing", which also catches students who stand up / walk in.
- everything else (transient walkers) is ignored.
Params: `min_span=8`, `stand_tol=0.05`, `static_cx=40`, `min_stand_seconds=3`.

## Signals — what works, what doesn't (measured on both rooms)
- **`face_visible`** (mean conf of nose+eyes keypoints) — **primary** separator.
  Audience ≈0% face-visible (backs of heads); instructor 80–99%.
- **`standing`** (hip-knee-ankle angle) — as a general posture test it FAILS by
  occlusion (`sitting` never fires — audience legs are always behind desks). BUT
  "stood for ≥3s" is a strong instructor signal: only the unoccluded mover shows
  legs. Must be **duration-gated** or it false-positives on students walking in.
- **positional motion** (`cx_std`) — the tiebreaker for a side-seated student
  whose face is visible but who never moves/stands (correctly → audience).
- **knee-angle `sitting`** — dead on this footage; don't rely on it.
Fallback chain for other rooms: if the instructor never leaves a podium (legs
always hidden), "standing" dies → fall back to face + motion + front-position,
or furniture/semantic detection (chairs=audience, whiteboard/podium=stage).

## Data artifacts in `data/` (cached — reuse, don't regenerate)
`data/` was cleaned to only current files. Contents:
- **Pose datasets** (stage-1 output; inputs to stage 2 — do NOT re-run detection):
  - **`pose_v2_22-32.json` (v2 22:00–32:00, 10min) = the STAGE-2 WORKING DATASET**
    — single clean instructor track (id 2), rich hold-then-pan motion (x range
    ~848px incl. far-left excursions to cx≈300, y range ~116px).
  - `pose_v2_5min.json` (v2 0–5min) — has the t≈76s occlusion-crossing test case.
  - `pose_v1_first5.json` (v1 0–5min) — the fragmentation test case (7 track ids).
  - `pose_5min.json` (v1 5–10min) — used for the scene_map stage/audience demo.
- **`camerapath_640_final.json`** — the current tuned stage-2 camera path.
- **`eptz_full_10min_final.mp4`** — the final render (640×360 + audio, matches
  the tuned config).
- **`regions_final.png`, `accel_final.png`** — live diagnostics for the current
  config (regenerate with plot_regions.py / plot_accel.py after any change).
- **`scene_map.png`, `scene_regions.json`** — stage vs audience analysis reference.
- **`clean_frame.png`** — clean bg frame (v2 t=480) for overlays.
Note: all intermediate tuning renders/plots/camerapaths were deleted; regenerate
any you need with the scripts (they're fast — stage 2 is seconds).

## Conventions
- Everything runs via `./venv/bin/python`. Keep temp/scratch renders in `data/`.
- OpenCV `VideoWriter` uses `mp4v`; **transcode to H.264** for shareable clips:
  `ffmpeg -y -i in.mp4 -c:v libx264 -pix_fmt yuv420p -crf 22 out.mp4`.
- Frame indexing: stage 1 records the **authoritative source frame index**
  (`CAP_PROP_POS_FRAMES`) so records survive inaccurate seeks. Detections are
  stored only on sampled frames (every `detect_every`); consumers hold/interp
  the gaps. `detect_every=5` is the working default.
- Boxes are absolute pixel `[x1,y1,x2,y2]` ints; `conf`/`face_score` rounded.

## Status & next steps
- [x] Stage 1 (detect) — built, dedup-tuned (conf/iou/IoMin).
- [x] Stage 1 (pose) — built; posture/face/full-body/head_box attributes.
- [x] Instructor detection (`classify_tracks`) — **validated on both rooms and
      both arrival periods; zero false positives after the duration gate.**
- [x] **Stage 2 — BUILT & TUNED** on the 10-min working set (`pose_v2_22-32.json`).
      Full pipeline order inside `stage2_plan.py`:
      `interpolated_target (head_box center)` → `suppress_transients` →
      `centered_smooth (presmooth)` → `look-ahead time-shift` →
      `plan_axis (deadzone + re-center hysteresis + accel-limited trapezoidal)`.
      **CURRENT TUNED CONFIG (640×360 crop)** → `camerapath_640_final.json`,
      render `eptz_full_10min_final.mp4`:
      ```
      python stage2_plan.py data/pose_v2_22-32.json --crop-w 640 --crop-h 360 \
        --deadzone-x 180 --deadzone-y 60 --max-speed-x 6 --max-speed-y 3 \
        --smooth-time 1.0 --suppress-transients 4 --presmooth 15 \
        --settle-frac 0.12 --lookahead 0.5 -o data/camerapath_640_final.json
      ```
      Result: calm (9.5% moving), peak accel **1 px/frame²** (the pixel-quant
      floor), motion 96% at |a|=0, symmetric ease-in==ease-out, 101px head margin.
- [~] Stage 3 — WORKS, not yet a script. Pattern: `draw_path.py --crop-out`
      (cv2 per-frame crop, silent) → ffmpeg remux source audio + h264:
      `ffmpeg -ss <startS> -t <durS> -i <source> -i <silentcrop> -map 1:v:0
       -map 0:a:0 -c:v libx264 -pix_fmt yuv420p -crf 23 -c:a aac -shortest out.mp4`.

### Stage-2 tuning learnings (durable — why the config is what it is)
1. **Deadzone must SCALE WITH CROP SIZE** (200px right for 1280 crop; too big for
   640). And size it to the subject's **natural in-place movement** (writing,
   gesturing, turning) so the camera reacts only to real relocations — the
   instructor swings ~200px in place at the board; dz≈180 holds through it.
   Bigger deadzone = less movement + looser frame + less margin.
2. **Re-centering** (`--settle-frac`): once a pan starts, commit to CENTERING the
   subject, don't stop at the deadzone edge — else he's left at the boundary and
   every turn re-triggers a micro-pan (pan events 237→50 when fixed).
3. **Symmetric accel limit** (trapezoidal controller): caps velocity change both
   directions so pan ONSETS are as soft as stops (SmoothDamp accelerated hardest
   at the start). `--smooth-time` = ramp time 0→max_speed.
4. **Look-ahead** (`--lookahead`): aim at the FUTURE target so pans start early +
   subject gets lead room. Decouples smoothness from margin — refills the margin
   soft starts would drain, so you can pick a softer smooth-time. This is what
   makes ~1.0 smooth-time optimal (was capped ~0.7 without it).
5. **Transient suppression** (`--suppress-transients`): holds through excursions
   that leave the deadzone and RETURN within the window (offline advantage).
   Handles sharp round-trips (t=76 crossing); does NOT handle in-place oscillation
   (that's what the deadzone size is for).
6. Peak accel can't go below **1 px/frame²** — integer-pixel crop quantization.

### Stage-2 tuning playbook (how to iterate — tune against numbers, not vibes)
The loop we used. Each pass is seconds (no video decode) except the final render.

1. **Plan** a path with the params you want to try:
   `python stage2_plan.py data/pose_v2_22-32.json --crop-w 640 --crop-h 360 <params> -o data/_try.json`
   → it prints **% moving** + **pan-x range**.
2. **Measure smoothness:** `python plot_accel.py data/_try.json -o data/_a.png`
   → prints **peak |accel|** (and the plot shows the velocity trapezoids).
3. **Measure framing safety:** `python plot_regions.py data/pose_v2_22-32.json data/_try.json -o data/_r.png`
   → prints **min head margin** (flags `HEAD CLIPPED` if the head leaves frame).
4. **Eyeball a hard moment** if needed (overlay of a window):
   `python draw_path.py data/_try.json --pose data/pose_v2_22-32.json --start-frame 41850 --nframes 400 -o data/_w.mp4`
   (far-left excursion ~frame 42000; frame 50000 = in-place writing/turning.)
5. Read the numbers, adjust one knob, repeat. Delete `data/_*` scratch when done.

**Target ranges (640×360 crop):** min head margin **> ~90px** (below ~60 risks
clipping); peak |accel| **1–2** (1 is the floor); % moving = taste (calmer ≈ 8–10%).

**Symptom → knob** (change ONE at a time):
| symptom | knob | direction | cost |
|---|---|---|---|
| nervous micro-pans as subject turns in place | `--deadzone-x` | ↑ (size to in-place swing) | looser frame, less margin |
| pans feel abrupt/jerky | `--smooth-time` | ↑ (softer ramps) | more moving time |
| subject drifts to edge on fast walks (low margin) | `--lookahead` | ↑ (anticipate) | — (nearly free; refills margin) |
| subject sits off-center during holds | `--settle-frac` | ↓ (center tighter) / check re-centering on | — |
| camera chases a passing student / brief excursion | `--suppress-transients` | ↑ | may ignore a real short move |
| camera moves too much overall | `--deadzone-x` | ↑ | looser frame, less margin |
| head clipped at frame edges | crop size | ↑ (wider) OR check clamp | — |

**Key coupling:** `--lookahead` decouples smoothness from margin (it refills the
margin that a soft `--smooth-time` drains) — so raise look-ahead FIRST, then you
can afford a softer smooth-time. Deadzone trades movement for framing tightness.
Start from the CURRENT TUNED CONFIG above and nudge from there.

### Open TODOs for stage 2/3
- **Decide final crop size** — 640×360 is low-res for delivery. 1280×720 = calmer
  wide look but can't center the subject at cx<640 (clamps). Re-tune deadzone if
  crop size changes (learning #1).
- **Verify the t≈76s crossing** is absorbed now (use `pose_v2_5min.json`).
- **Fragment-merging** for the video_1 multi-id case (`pose_v1_first5.json`) —
  the current classifier labels all fragments instructor, but the aim path needs
  them stitched into one continuous target (only ~51% frame coverage otherwise).
- **Formalize `stage3_render.py`**; add higher-res/upscale option.
- **Headroom composition** — currently aims crop CENTER at head_box center; could
  bias the head toward the upper third.
- **Make stage-2 params SCALE WITH OUTPUT SIZE (resolution-independent).** Right
  now deadzone/max-speed/etc. are absolute pixels hand-tuned for the 640×360 crop,
  so changing crop size means re-tuning (see learning #1). Instead express them
  relative to output dimensions and/or — better — to the **subject's head_box
  size** (its width/height is a natural, content-aware scale: how big the person
  appears). E.g. deadzone ≈ k·head_width, max-speed/accel and settle as fractions
  of the frame or head size. Would let one config work across crop sizes, camera
  distances, and rooms without per-case tuning.
- **Automatic zoom in/out (dynamic crop size) for MULTIPLE presenters.** Today the
  crop size is FIXED. Add zoom so the crop widens to frame all active presenters
  and tightens back to one when solo (co-teachers, Q&A, panel). Pieces needed:
  (a) the classifier already finds multiple "stage" tracks — decide who is
  *actively presenting* right now (persistence + maybe facing/motion); (b) crop
  size = fit the union of active-presenter head_boxes (+ padding), locked to the
  output aspect ratio; (c) smooth the ZOOM like we smooth the pan — velocity/accel
  limits + deadzone + look-ahead on crop size, so it eases in/out and doesn't
  pump; (d) a min zoom (tightest solo framing) and max zoom (widest = whole
  stage). This subsumes the open "second presenter" decision and pairs naturally
  with head-size-based param scaling (zoom changes apparent head size → params
  adapt). Stage 3 must then handle a per-frame-varying crop rect scaled to a
  fixed output WxH (cv2 resize already does this; just feed varying w,h).

## Known test cases (validate stage 2 against these)
- **video_2 @ t≈76s (frame 2280) — occlusion crossing.** A student (track id 6)
  walks left→right directly in front of the instructor (id 1). id 1 is NOT lost,
  but for ~2 frames (2275–2280) the detection box merges with the student: box
  centroid pulled ~10–20px right, `head_box` aim drifts ~10px, `posture` flips to
  `unknown`, and id 6 drops out for exactly frame 2280. Played at speed it looks
  like the box lurches at the passing student. The anomaly is self-announcing
  (area spike + posture→unknown mid-standing-run + a second track crossing the
  same x) → stage 2 should reject those frames and interpolate the aim through
  them. Good clean, reproducible case for smoothing + outlier rejection.
- **video_1 first 5 min — fragmentation / gap coverage.** Instructor fragments
  into 7 track ids (4, 28, 54, 70, 73, 78, 82) as he roams and self-occludes
  behind the podium → instructor `head_box` present in only ~51% of frames.
  Validates fragment-stitching + gap-bridging (raw interpolation with a small
  `--max-bridge` leaves holes here; needs the fragments merged into one subject).
- **video_1 first 5 min & video_2 first 5 min — arrival churn.** Many students
  walk in and briefly stand; the duration-gated classifier must NOT tag them as
  instructor (currently passes: 0 false positives on both).

## Open decisions for stage 2 (not yet settled with user)
- Output aspect ratio / resolution (e.g., 1080p 16:9, vertical 9:16, or same-ratio
  tighter crop). Drives the whole crop logic.
- Subject policy when instructor + a genuine second presenter (co-teacher / Q&A):
  "the persistent stander" doesn't yet disambiguate two simultaneous presenters.
- Whether/when the audience is ever framed (establishing "wide" beats).
