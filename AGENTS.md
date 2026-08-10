# ePTZ — Electronic Pan-Tilt-Zoom (auto-crop from a fixed camera)

## What this project is
Take a video from a **fixed-position camera** (lecture/classroom footage),
detect people, decide a moving crop that follows the subject like a camera
operator, and render a cropped output file. This is **ePTZ** (electronic
pan-tilt-zoom) done in software.

## Read this first on a new session
1. **This AGENTS.md** (auto-loaded — `CLAUDE.md` is a one-line `@AGENTS.md`
   import, so Claude Code and other agent tools read the same file) — architecture,
   decisions, findings, status.
2. Only then open the specific script or `data/` artifact the task needs.
   Don't re-run detection to "see the data" — the JSONs in `data/` are cached.
3. Don't re-extract or re-probe the source videos; their metadata is below.

## Three-stage architecture (offline by design)
The whole approach is **offline batch**, which is the core advantage: stage 2
has the *entire* detection timeline, so it can anticipate movement and make
decisions a live system never could (ignore a walk-through before it happens,
stitch a fragmented subject, ease into a reveal).

```
Stage 1   video -> detections JSON   (detect people + pose signals)          [BUILT]
Stage 2a  JSON  -> segments JSON     (static HOLDS + fitted walks between)   [BUILT]
Stage 2b  segs  -> camerapath JSON   (round the corners into a path)         [BUILT]
Stage 3   path + video -> output.mp4 (crop + encode + remux audio)   [WORKS; not yet a script]
```
Design principle: **stage 1 records signals and makes NO decisions**; all
intelligence (who to frame, how to move) lives in stage 2. The JSON between
stages is inspectable/cacheable so stage 2 (the part we tune most) re-runs in
seconds without touching video or GPU.

**Stage 2 does not chase the subject** — it SOLVES for where the camera should
sit. Rather than following an aim point and reacting when it strays, stage 2a
finds the smallest set of static positions that keep him framed for the whole
timeline, and stage 2b connects them. See "Stage 2" below.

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
- **stage2_segment.py** — **STAGE 2a**: pose JSON → `segments.json`.
  Static holds + the fitted walk between each pair. See "Stage 2".
- **stage2_path.py** — **STAGE 2b**: segments → `camerapath.json` by
  rounding the corners of the piecewise-linear path. `--blend-time`, `--jerk-limit`.
- **plot_segments.py** — segmentation diagnostic: holds + coverage bands + the
  fitted walk lines with their crossing points, subject path on top.
  `--camerapath` overlays any camerapath for comparison.
- **plot_accel.py** — camera velocity + acceleration (x) from a camerapath;
  reports peak |v| and peak |a|. Smoothness diagnostic (run before/after tuning).
  Reads the float `center` when present (see stage 2) — the int `crop` quantizes
  accel to a fake 1px floor. `--start-frame/--nframes` zooms a window
  (derivatives are taken on the FULL path first, so edges are real).
  `--pose <pose.json>` adds a top panel: instructor head_box cx vs camera center
  with the coverage band shaded — the plot that shows *why* each pan fired.
  Busiest window in the working set: **`--start-frame 51300 --nframes 900`**.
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
- **Segmentation pipeline (CURRENT)** — regenerate with the config above:
  - **`segments_c170.json` / `camerapath_c170.json` / `eptz_c170_10min.mp4`** —
    THE DEFAULT CONFIG render. `regions_c170.png`, `accel_c170.png` = diagnostics.
  - **`coverage_sweep.png`** — the R=100..300 sweep graph (learning S9).
  - Coverage A/Bs, all at k=0.75 / blend 2s so coverage is the only variable:
    `eptz_c100_10min.mp4` (R=100, 25 pans, tight), `eptz_c150_10min.mp4` (R=150),
    `eptz_k075_blend2_10min.mp4` (R=200). Plus `segments_c100/c150.json`,
    `camerapath_c100/c150.json`, `segments_c150.json`.
  - `camerapath_k075_b2.json` — R=200 at blend-time 2s, the lowest peak accel
    measured (0.061); its render is `eptz_k075_blend2_10min.mp4`.
  - `transition3_walk.mp4` completes the transition A/B set (`--pan-span walk`).
  - `segments_k05.json` / `camerapath_k05.json` / **`eptz_k05_10min.mp4`** — the
    current render (k=0.5). `regions_k05.png` = its margin check.
  - `segments_640.json` / `camerapath_seg.json` / `eptz_segmented_10min.mp4` —
    the same thing at k=1.0 (pans at his full walking speed).
  - `segments_band.json` / `camerapath_band.json` — the OLD band-window fit, kept
    for A/B (`--transit-fit band`). `segments_walk.json` / `camerapath_walk.json`
    = `--pan-span walk`. `segments_k075.json` / `camerapath_k075.json` = k=0.75.
  - `segments_refined.png`, `segments_640.png`, `segments_transits.png` —
    segmentation diagnostics (holds, bands, fitted walks).
  - `accel_seg_full.png` — velocity/accel of the segmentation path.
  - Clip A/Bs for the transition-fit question: `transition3_band.mp4` (old fit,
    0.91 px/f), `transition3_seg.mp4` (k=1.0), `transition3_k075.mp4`,
    `transition3_k05.mp4`; `pan7_walk.mp4` vs `pan7_seg.mp4` (the `--pan-span
    walk` failure case).
- Per-config diagnostics (`accel_*.png`, `regions_*.png`, `segments_*.png`) are
  all REGENERABLE in seconds from the JSONs — delete freely, don't archive them.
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

## Stage 2 — segmentation pipeline
There is almost nothing to tune here:
the pan speed, the pan timing and the acceleration are all MEASURED from the
subject, not chosen. **The defaults ARE the config** — bare commands reproduce
`eptz_c170_10min.mp4` exactly:
```
python stage2_segment.py data/pose_v2_22-32.json -o data/segments_c170.json
python stage2_path.py data/segments_c170.json -o data/camerapath_c170.json
```
i.e. `--coverage 170`, `--pan-speed-frac 0.75`, `--blend-time 2.0`.
Result: **10 pans**, camera static ~89% of the time,
peak |v| 3.64 px/frame, peak |a| 0.061 px/frame², **min head margin 112px**,
mean |subject−camera| 63px, hold-center error 0.0px.
Hold durations (s): 40, 29, 0, 30, 0, 28, 89, 160, 75, 38, 10, 14, 35 — the two
zeros are absorbed (learning S9).

**Why these three numbers** (all from the R=100..300 sweep, learning S9):
- `--coverage 170` — best value on the curve: one more pan than R=200 buys 21px
  of margin (90.8→112) for no change in offset, accel or % moving. R=200 is the
  max-safety limit and the only R with zero degenerate holds; past 210 the margin
  falls off a cliff to NEGATIVE (head clipped) by R=290.
- `--pan-speed-frac 0.75` — pans at 3/4 his walking speed. LOOK decision, not a
  quality one: 0.5 and 1.0 measure nearly the same (learning S5). Still open.
- `--blend-time 2.0` — halves peak accel vs 1.0s at no framing cost. `k` and
  `blend_time` are independent: k sets cruise speed, blend sets how gently it
  gets there.

### How it works
1. **Segment** (`segment_axis`) — a hold `[i,j)` is coverable by ONE static center
   iff the subject's x-range fits `2R` (`--coverage`, default 200px). Greedy
   longest-first is **provably optimal** for minimum hold count: the feasibility
   test is prefix-monotone, so by an exchange argument greedy's k-th boundary is
   always at least as far right as any other solution's.
2. **Fit each walk** (`fit_transit`) — least-squares line over the frames he is
   genuinely MOVING (speed > `max(0.3, 0.25*peak)` in that window, travelling
   toward the next hold, and carrying him ≥40% of the center-to-center distance).
   Slope = his walking speed. Fits are excellent: **r² ≥ 0.987 on all 9**, mean
   0.991 — his walks are essentially constant-velocity.
3. **Schedule the pan** — extrapolate the line to where it crosses each hold
   center: those instants are when he LEAVES the old framing and ARRIVES at the
   new. `--pan-speed-frac k` scales the camera to `k×` his speed, stretching the
   window by `1/k` about its midpoint (symmetric lag).
4. **Refine to a fixed point** — cut the walk frames out of the neighbouring holds,
   re-centre each hold on what remains (occupancy median = minimises mean
   |subject−center|), refit, repeat. Converges in 3 iterations.
5. **Round the corners** (`stage2_path.py`) — velocity is a square wave (0 in
   holds, the fitted slope in walks); box-filtering it turns each step into a
   linear ramp = parabolic position blends (LSPB). Accel is bounded by
   `walk_speed/(blend_time*fps)` **by construction**, no controller needed.

### Stage-2 segmentation learnings
S1. **The holds' feasible band collapses under maximal greedy.** Band =
   `[hi-R, lo+R]`, width `2R-(hi-lo)`; greedy packs the span to exactly 2R, so the
   band is ~1px and the occupancy median has nowhere to go (mean offset 97px).
   Cutting the WALK frames out of the hold shrinks its span and reopens the band
   to a median of **169px** → mean offset **64px**. This is why step 4 exists.
S2. **Fit the walk by SPEED, not by position between the centers.** The original
   window ("frames where `c_from < x < c_to`") fails in both directions: the walk
   starts before he reaches `c_from` (first half discarded) and if he settles SHORT
   of `c_to` it never detects arrival, so it keeps fitting through however long he
   then stands still. That flattened transition 3 to slope 0.91 at r²=0.73 when
   his real walk was 2.45 px/f (fit range 46709–46910; he arrived at 46810 and
   stood at ~928 < `c_to`=948.7). Speed-based: 2.45 px/f, r²=0.997, transit offset
   190.8→26.3px. `--transit-fit band` reproduces the old behaviour for comparison.
S3. **S2 also broke a circular dependency.** The old window depended on the
   centers, which are computed FROM the windows — so r² DEGRADED as the loop
   refined (0.964→0.919 over 8 iterations). Speed-based fits are center-independent:
   r² is now identical to 4 decimals on every iteration, and convergence dropped
   8→3 iterations. A fit whose r² moves during refinement is this bug.
S4. **Scheduling the pan off the coverage BOUNDARY is wrong** — that is when the
   old center stops covering him, not when he walked. Carving a fixed pan window
   out of the hold end (`--pan-time`) made things monotonically WORSE the longer
   the window (transit offset 207→281px as pan-time went 1→4s): a longer window
   starts earlier, so the camera leaves while he is still behind it. Same over-lead
   over-lead failure. `--pan-time` is now default 0 and
   effectively dead; the fitted crossings schedule the pans.
S5. **`--pan-speed-frac` is nearly free down to 0.5.** Worst transit offset:
   k=1.0 → 148px, 0.75 → 152px, 0.5 → 150px, **0.35 → 192px** (breaks). Peak |v|
   and |a| halve from k=1.0 to 0.5 at no framing cost, because the window is
   stretched about its MIDPOINT so the lag stays symmetric. Below 0.5 he crosses
   the whole frame before the camera arrives.
S6. **`--pan-span walk` (bracket his walk exactly, ignore speed) does NOT give a
   consistently slower camera.** Camera speed becomes pure geometry — its distance
   over his walk duration — and the ratio scatters **0.09 to 2.27** across the 9
   pans (pan 4 crawls at 0.29 px/f; pan 7 whips at 5.89, faster than he walks and
   the fastest motion in the path). Worst transit offset 148→184px. Use
   `--pan-speed-frac` instead: it holds the ratio to 0.48–0.50 across all 9.
S7. **Almost nothing is a free parameter.** Pan speed, pan timing and
   acceleration are all MEASURED from the subject rather than chosen. The real
   knobs are `--coverage` (the one creative decision: pan count vs
   framing tightness — 9 pans at R=200, 25 at R=120) and `--blend-time`. Watch
   that `--coverage` now carries weight several knobs used to share, so sanity-
   check it per room. `--presmooth`/`--suppress-transients` are hand-tuned holdovers.
S8. **Known rough edges on the working set:** hold 1's center pins to 320.0 = the
   left frame-edge clamp (he stands beyond what a 640 crop can center — crop-size
   decision, not a bug); the two short holds at frames ~55300–55900 (12.0s, 15.6s)
   carry the worst transit offsets (148px, 107px); `speed_frac=0.25` and
   `min_speed=0.3` in `fit_transit` are hard-coded — the 0.3 px/frame floor is the
   value most likely to need changing in a room where he moves more slowly.

S9. **The coverage sweep (R=100..300 by 10, k=0.75, blend 2s) — R=200 is a wall.**
   Three metrics break within two steps of it, and margin then falls off a cliff:
   ```
   R    pans  offset  margin  moving   absorbed holds
   100   25    38.0   103.8   25.2%    10
   130   14    54.9   151.6   15.2%     4
   150   13    62.3   127.3   14.4%     3
   170   10    63.3   112.1   11.4%     2   <- DEFAULT (best value)
   180    9    63.3   102.1   11.0%     2
   200    9    63.2    90.8   11.1%     0   <- max safety, only R with 0 absorbed
   210    8    70.8    75.1    9.1%     0
   220    8    96.7    60.9    8.5%     0   <- offset jumps 63->97
   290    5    95.5    -2.2    5.2%     0   <- HEAD CLIPPED
   ```
   Past 210 you buy nothing: one fewer pan for 33px of offset and 30px of margin.
   Below 200 the pan count is the only thing that really moves — offset improves
   steadily but margin is NOISY (168.7 at R=110, 126.5 at R=120) because it is a
   MINIMUM over the whole clip, decided by one worst frame that jumps around.
   Do not read small margin differences as signal.
   **The degenerate-hold band is the constraint the metrics miss**: from R=100 to
   190 the segmenter emits holds too short to stop at (15 at R=100, 2 at R=170,
   1 at R=190); only R=200 hits zero. R=170's "10 pans" is really 10 moves, two
   of which are compound (a hold absorbed mid-move). Sweep reproduces in ~8s:
   `scratchpad/sweepR.py` pattern — plan both stages per R, score margin with
   `plot_regions.head_extents`. Graph: `data/coverage_sweep.png`.

## Status & next steps
- [x] Stage 1 (detect) — built, dedup-tuned (conf/iou/IoMin).
- [x] Stage 1 (pose) — built; posture/face/full-body/head_box attributes.
- [x] Instructor detection (`classify_tracks`) — **validated on both rooms and
      both arrival periods; zero false positives after the duration gate.**
- [x] **Stage 2 — segmentation pipeline BUILT & TUNED** (`stage2_segment.py` +
      `stage2_path.py`). Defaults are the config; see "Stage 2" above.
      NOTE: an earlier reactive controller (`stage2_plan.py`) was built, tuned and
      then REMOVED once this replaced it — it is in git history up to commit
      f1c2623 if a comparison render is ever needed. Its `data/camerapath_640_*`
      artifacts have been deleted (they were not reproducible without the script).
- [~] Stage 3 — WORKS, not yet a script. Pattern: `draw_path.py --crop-out`
      (cv2 per-frame crop, silent) → ffmpeg remux source audio + h264:
      `ffmpeg -ss <startS> -t <durS> -i <source> -i <silentcrop> -map 1:v:0
       -map 0:a:0 -c:v libx264 -pix_fmt yuv420p -crf 23 -c:a aac -shortest out.mp4`.

### Open TODOs — segmentation pipeline
- **Expose `speed_frac` / `min_speed`** from `fit_transit` as CLI flags (see S8).
- **Decide k** — `--pan-speed-frac` 0.5 vs 1.0 is an unresolved LOOK call; both
  are rendered. The numbers do not separate them (S5).
- **Short-hold cluster** at frames ~55300–55900 — two holds under 16s with the
  worst transit offsets. Possibly merge holds shorter than some minimum.
- **Vertical is never segmented on**, only checked (`--coverage-y`, all 10 holds
  pass). If a room has real vertical movement this needs its own segmentation.
- **`--coverage` should scale with crop size / head size** — same resolution-
  independence problem as the crop-size TODO below.
- **Fragment-stitching** still unsolved for video_1 (see the test case below).

### Open TODOs for stage 2/3
- **Decide final crop size** — 640×360 is low-res for delivery. 1280×720 = calmer
  wide look but can't center the subject at cx<640 (clamps). `--coverage` should
  be re-checked if crop size changes.
- **Verify the t≈76s crossing** is absorbed now (use `pose_v2_5min.json`).
- **Fragment-merging** for the video_1 multi-id case (`pose_v1_first5.json`) —
  the current classifier labels all fragments instructor, but the aim path needs
  them stitched into one continuous target (only ~51% frame coverage otherwise).
- **Formalize `stage3_render.py`**; add higher-res/upscale option.
- **Headroom composition** — currently aims crop CENTER at head_box center; could
  bias the head toward the upper third.
- **Make stage-2 params SCALE WITH OUTPUT SIZE (resolution-independent).** Right
  now `--coverage` is absolute pixels chosen for the 640×360 crop, so changing
  crop size means re-checking it. Instead express it
  relative to output dimensions and/or — better — to the **subject's head_box
  size** (its width/height is a natural, content-aware scale: how big the person
  appears). E.g. coverage ≈ k·head_width. Would let one config work across crop sizes, camera
  distances, and rooms without per-case tuning.
- **Automatic zoom in/out (dynamic crop size) for MULTIPLE presenters.** Today the
  crop size is FIXED. Add zoom so the crop widens to frame all active presenters
  and tightens back to one when solo (co-teachers, Q&A, panel). Pieces needed:
  (a) the classifier already finds multiple "stage" tracks — decide who is
  *actively presenting* right now (persistence + maybe facing/motion); (b) crop
  size = fit the union of active-presenter head_boxes (+ padding), locked to the
  output aspect ratio; (c) smooth the ZOOM like we smooth the pan — velocity/accel
  limits on crop size, so it eases in/out and doesn't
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
