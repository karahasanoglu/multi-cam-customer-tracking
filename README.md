# Café Customer Tracking: Multi-Camera Tracking and Group Activity

From the footage of four fixed cameras in a café, the system:
- detects and tracks people, and gives the same person the same number in every camera;
- measures table occupancy, sitting times and queue waiting times;
- predicts the activity of the group at each table (Working / Eating / Fighting / Queueing / Other).

The results are shown in the browser, on a live dashboard.

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | System, services, pipeline, activity model and all model results |
| [TEST_RESULTS.md](TEST_RESULTS.md) | Results of the unit, system and stress tests |
| `data/cafe_rt/README.md` (`tools` branch) | Format of the sequence folders |

| Branch | Contents |
|---|---|
| `main` | The running system: dashboard, live analysis, offline jobs |
| `tools` | `main` + `cafe/tools` (calibration, zone drawing, clip preparation) and `data` (ground-truth labels, other sequences) |
| `tests` | `tools` + `tests`: unit, system and stress tests |

## 1. Installation

Requires Python 3.11, a CUDA-capable GPU and `ffmpeg` on the PATH.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install boxmot==26.0.0 --no-deps
```

Installing boxmot with its dependencies downgrades opencv, hence `--no-deps`.

The model weights are not in the repo (about 68 MB). Download them from the shared Drive and put them under `models/`:

| File | Purpose |
|---|---|
| `pose_yolo26s.pt` | Person and pose detection |
| `reid_osnet_ibn_x1_0.pt` | Appearance vector (ReID) |
| `posture_lstm.pt` | Sitting / standing |
| `gad.pt` | GAD (Group Activity Detection): our own model that predicts what the people at a table are doing together, from their skeletons over 5 s (Conv1d + BiLSTM per person, self-attention over the group). It is not the model proposed in the Café paper |
| `live_tracker/{camera,person,merge}_{A,B,C,E,F,all}.joblib` | Small decision models of the live number tracking: `camera` links a box to a track within the camera, `person` links the track to the right person, `merge` decides whether two numbers are the same person. A file with a venue letter was trained with that venue left out; if a venue has no file, `all` is used |
| `best_table_seg.pt` | Table segmentation; used only when the dashboard is started with `--table` |

## 2. Usage

Run all commands from the repo root.

### Dashboard and live analysis

```
python -m cafe.dashboard.serve
```

Open `http://localhost:8800` in the browser, pick a clip on the **Live** page and start the analysis. This single command is
enough: the analysis service (a separate process that uses the GPU) starts by itself on the first analysis and stops when the
dashboard closes.

- Another port: `--port 8801`.
- Table outlines from the table model: `--table`. By default the hand-drawn tables in `scenes/` are used. With `--table`,
  the model runs once per clip at session start on 20 frames of the first 10 s of every camera, and its outlines replace
  the hand-drawn ones they overlap. Table numbers do not change, a table the model misses keeps its hand-drawn outline, and
  an outline that matches no hand-drawn table is ignored. A table with `"keep_drawn": true` in `zones.json` always keeps its
  hand-drawn outline (C_s03: tables drawn half on purpose, so that the man alone on the sofa is not seated at them). Queue, counter, staff and mirror zones stay hand-drawn. The
  outlines are saved as images in `outputs/table_maps/<clip>/`.
- A session that finishes or is stopped midway (at least 10 s) is saved under `outputs/dashboard/sessions/` and appears on
  the other pages. **Previous sessions are deleted every time the dashboard starts.**

### Offline jobs

```
python -m cafe.offline.prepare --seqs A_s01 C_s03           # tracking + identity + statistics + activity + video
python -m cafe.offline.run --seq C_s02 --cams 17 18 19 20   # multi-camera tracking only
python -m cafe.offline.activity --run outputs/multicam/<output>
python -m cafe.offline.table_stats --run outputs/multicam/<output>
python -m cafe.offline.single_camera --seq E_s02 --cam 13   # single camera
```

Without `--seqs`, `prepare` processes every clip in the list. The dashboard does not show these results, only its own live
sessions. Outputs are written to `outputs/multicam/<clip>_camXX_..._<tag>/`:

| File | Contents |
|---|---|
| `grid.mp4`, `activity.mp4` | Four cameras; numbers, tables and activity |
| `tracks.csv` | Frame, camera, local / global number, table, posture, zone, box |
| `activity.csv`, `activity_stats.json` | Activity per person and per table |
| `stats/` | `masalar.csv` (tables), `oturuslar.csv` (sittings), `donemler.csv` (periods), `kuyruk.csv` (queue), `ozet.md` (summary) |
| `run.json`, `qa.json` | Settings and label-free self-consistency measurements |
| `evidence.npz`, `keypoints.npz` | Evidence of the identity step, and skeletons |

## 3. Tests

The tests are on the `tests` branch:

```
git switch tests
python -m unittest discover -s tests      # unit tests, ~10 s, no GPU or clips needed
python -m tests.system.run                # system and stress tests, ~15 min, needs the GPU and the clips
```

Like the dashboard, the system tests delete the saved live sessions.

Last recorded run (24 December 2026): 179/179 unit tests and 20/20 system and stress tests passed. Every test and the
measured values are described in [TEST_RESULTS.md](TEST_RESULTS.md).

**Unit tests**

| File | What it checks | Tests | Result |
|---|---|---|---|
| `test_bundle_calib.py` | Camera calibration | 7 | ✅ all passed |
| `test_dashboard.py` | Dashboard and session recording | 6 | ✅ all passed |
| `test_lens.py` | Lens distortion model | 6 | ✅ all passed |
| `test_live_fixes.py` | Live display, staff and queue rules | 8 | ✅ all passed |
| `test_live_ids.py` | Windowed identity | 1 | ✅ all passed |
| `test_live_tracker.py` | Live number tracking | 49 | ✅ all passed |
| `test_multicam.py` | Camera synchronisation | 3 | ✅ all passed |
| `test_offline_ids.py` | Offline number merging and relabelling | 10 | ✅ all passed |
| `test_pair_llr.py` | Learning the "same person?" evidence | 10 | ✅ all passed |
| `test_qa.py` | Label-free quality checks | 14 | ✅ all passed |
| `test_rig.py` | Loading the four cameras together | 3 | ✅ all passed |
| `test_runtime.py` | Single-camera flow and files | 13 | ✅ all passed |
| `test_table_stats.py` | Table and queue statistics | 6 | ✅ all passed |
| `test_tracklet_ids.py` | Offline global identity | 25 | ✅ all passed |
| `test_world_tracking.py` | Online tracking on the floor plane | 18 | ✅ all passed |

**System and stress tests**

| Test | What it does | Result |
|---|---|---|
| `api` | Missing clip, wrong parameters, attempts to leave the folder, corrupt and oversized data | ✅ passed |
| `clips` | Starts every clip and moves to the next one after 25 frames | ✅ passed |
| `load` | 30 clients send requests continuously while a clip is processed end to end, with a pause midway | ✅ passed |
| `crash` | The analysis service is killed, then started and stopped quickly 10 times | ✅ passed |
| `long` | E_s05: 1318 frames, 4 cameras | ✅ passed |
| `window` | The second method, not used by the dashboard, and its final-result step | ✅ passed |
| `offline` | Every step from tracking to the presentation video | ✅ passed |

## 4. Where do the clips go?

The 17 dashboard clips live under `cafe/dashboard/clips/`. **The full dataset is not needed:** download the clip folders from
the shared Drive and copy them here (about 16 GB in total; you can also download only some of them, the dashboard shows only
the clips it finds).

```
cafe/dashboard/clips/
  C_s02/                               clip name: <venue letter>_<name>
    clip_map.csv                       the dataset clip and frame of every frame
    cam17/frames/000001.jpg, 000002.jpg, ...
    cam18/frames/...                   frame i is the same moment in every camera (5 FPS, 1920x1080)
    cam19/frames/...
    cam20/frames/...
  C_s03/ ...
```

On the Drive every clip is a separate zip. Extract `C_s02.zip` into `cafe/dashboard/clips/` (the result must be
`cafe/dashboard/clips/C_s02/cam17/...`). The `models` folder is not zipped; copy it as it is into the repo root.

The frames are not in git, `clip_map.csv` is. Restart the dashboard after copying. **Zones and calibration are not part of the
clips and are not downloaded separately:** they are in the repo.

```
scenes/C/
  staff.json                           staff registry of the venue (if any)
  C_s02/
    cameras.json                       calibration of the four cameras
    tables.json                        table number per camera -> shared table number
    cam17/zones.json ... cam20/zones.json    table, counter, queue, staff and mirror zones
```

Sequences that are not on the dashboard are under `data/cafe_rt/sequences/` on the `tools` branch, in the same format.

The commands below use `cafe.tools`, which is on the `tools` branch (`git switch tools`).

**Building the frames from the dataset instead of the Drive:**

```
python -m cafe.tools.rebuild_sequence --seq C_s02 --zip <path to Cafe_Dataset.zip>
```

**Adding a new clip from the dataset:**

1. Extract the frames: `python -m cafe.tools.rebuild_sequence --seq C_s06 --zip <zip> --cams 17 18 19 20 --clips 201 212`
   (the frames are written to `data/cafe_rt/sequences/C_s06`; the folder can also be moved to `cafe/dashboard/clips/`)
2. Prepare the geometry: if the cameras did not move, copy the files of the same venue; if they only rotated, transfer them
   with `cafe.tools.transfer_seq`. The ranges in which they did not move are in
   [the table below](#venues-cameras-and-clip-ranges).
3. Add the clip to [cafe/core/clips.json](cafe/core/clips.json): `{"seq": "C_s06", "cams": [17, 18, 19, 20]}`.
   Without this it does not appear on the dashboard.

**Processing your own videos** (offline; a calibrated venue whose cameras have at most rotated):

```
<folder>/cam13.mp4, cam14.mp4, cam15.mp4, cam16.mp4      (or cam13/video.mp4, ...)

python -m cafe.tools.run_clip --input <folder> --name <name> --reference E_s01
```

`cafe.tools.make_clips` creates the `data/clips/<name>/` folder (one mp4 per camera, from the zip); the live side does not
read it.

## 5. The Café dataset

The footage comes from the **Café** dataset: D. Kim, Y. Song, M. Cho, S. Kwak (POSTECH), *Towards More Practical Group
Activity Detection: A New Benchmark and Model*, ECCV 2024 ([paper](https://arxiv.org/abs/2312.02878),
[project page](https://dk-kim.github.io/CAFE)).

- 6 different cafés with 4 fixed cameras each (24 in total); 1920×1080, about 30 FPS.
- 10,297 clips of about 6 s each, more than 4 hours in total; 3–14 people per clip, 3.5 million person boxes.
- Six group activities (queueing, ordering, eating, working, fighting, taking selfie) and people who belong to no group.
- Two splits in the paper: by venue (train A, B, C, D / validation E / test F) and by camera.

**We use it differently.** The paper evaluates the 6-second clips one by one, camera by camera. We join consecutive clips into
sequences of 1–4 minutes and track people through time with the four cameras together. The footage is reduced to 5 FPS.
Because clips are appended one after another, the footage jumps back by about 1 s at every clip boundary. Our results are
therefore not directly comparable with the tables in the paper.

### Venues, cameras and clip ranges

The venue letters are the same as in the paper. The paper gives no camera numbers; which cameras belong to which venue was
found by matching the clip counts in the zip with the paper's clip counts per venue (all six match exactly one venue).

| Venue | Cameras | Clips (4 cameras) | Clip numbers | Role in the paper (venue split) |
|---|---|---|---|---|
| **A** | 1–4 | 1851 | 0–462 | train |
| **B** (outdoor) | 9–12 | 1628 | 0–406 | train |
| **C** | 17–20 | 1616 | 0–403 | train |
| **D** | 21–24 | 1614 | 0–405 | train |
| **E** | 13–16 | 1423 | 0–355 | validation |
| **F** | 5–8 | 2165 | 0–541 | test |

Clips covered by each sequence (bold ones are on the dashboard):

| Venue | Sequence: clip range | Clips for which the calibration is valid |
|---|---|---|
| A | **A_s01**: 441–459, **A_s02**: 428–446, **A_s03**: 417–462, **A_s04**: 418–434 | 409–462 |
| B | **B_s01**: 261–279, B_s02: 285–303, B_s03: 305–315, B_s05: 258–270, **B_s06**: 292–304 | about 258–304 (B_s03 was calibrated separately) |
| C | C_s01: 151–168, **C_s02**: 178–197, **C_s03**: 251–266, **C_s04**: 201–216, **C_s05**: 239–250 | separately 151–200, 201–250, 251–301 |
| D | D_s01: 378–386 | no calibration, not used |
| E | E_s01: 23–31, **E_s02**: 324–332, **E_s03**: 130–138, **E_s04**: 151–171, **E_s05**: 315–355, **E_s06**: 77–93; cameras 15–16 only: E_k01: 55–76, E_k02: 160–181, E_k03: 208–229, E_k04: 260–281 | separately 0–49, 50–99, 100–149, 150–200, 304–355 |
| F | F_s01: 23–31, F_s02: 183–191, F_s03: 526–534, F_s04: 280–298, F_s05: 300–318, **F_s06**: 377–387, **F_s07**: 300–312 | 280–384 (camera 6 moved at 390) |

- A "valid" range means the clips in which the cameras did not move; a clip outside the range needs its geometry prepared
  again.
- The activity model (GAD) was trained and tested only on clips from venues **F and C** (cameras 5–8 and 17–20).
- Cross-camera identity labels exist only for E_s01, E_s02 and E_s03.

## 6. Directory structure

```
cafe/
  config.py      settings and all paths
  core/          shared code: used by every part, depends on none of them
    tracking/      single camera: pose, ReID, Deep OC-SORT, posture, zones
    multicam/      calibration, cross-camera identity, live tracking, table and queue statistics
    activity/      GAD, features, group decisions, presentation video
    results/       files read by the dashboard, floor plan
    clips.json     the dashboard clips
  analysis/      SERVICE 1: live analysis (GPU)
  dashboard/     SERVICE 2: web server and interface (static/)
    clips/         frames of the dashboard clips (not in git, from the Drive)
  offline/       offline jobs: prepare, run, activity, build, table_stats, single_camera
  tools/         `tools` branch only: python -m cafe.tools.<tool>
scenes/          geometry of the venues and sequences
data/            `tools` branch only: sequences that are not on the dashboard, and labels
models/          weights (not in git)
outputs/         results (not in git)
tests/           `tests` branch only: unit tests; tests/system: system and stress tests
```

## 7. Tools

The tools are needed only to prepare a new venue or clip, so they are on the `tools` branch (`git switch tools`).
`python -m cafe.tools.<tool> --help` lists the options of each tool.

| Tool | What it does |
|---|---|
| `rebuild_sequence` | Extracts the frames of a sequence from the zip, adds a new sequence |
| `make_clips` | Random, synchronised mp4 excerpts from the zip |
| `run_clip` | Processes new videos with one command (geometry transfer + tracking) |
| `calib_assist` | Background without people, point candidates, matching between sequences |
| `calib_lines` | Lens coefficient and focal length from vanishing points |
| `landmark_tool` | Marking common points in the four cameras (browser) |
| `bundle_calib` | Joint calibration of the four cameras (`cameras.json`) |
| `validate_calib` | Validation of the calibration without measurements |
| `calib_check` | Label-free check with body keypoints (median < 8 px, p90 < 18 px) |
| `refine_rotation` | Refinement of the camera rotation (`cameras_rot.json`) |
| `transfer_seq` | Transfers calibration and zones to a sequence whose cameras rotated |
| `zone_tool` | Table, counter, queue, staff and mirror zones (browser) |
| `table_tool`, `seed_table_corners`, `apply_table_corners` | Drawing table corners, transferring them, writing them to the files |
| `match_tables` | Matches the table numbers of the cameras (`tables.json`) |
| `staff_tool` | Staff registry (`staff.json`) |
| `replay_ids` | Replays the windowed identity on recorded data |

Order for a new venue: `calib_assist background` → `calib_lines` → `landmark_tool` → `bundle_calib` → `validate_calib` →
`zone_tool` / `table_tool` → `match_tables --geometry` → `staff_tool`; after the first tracking run, `calib_check`.
