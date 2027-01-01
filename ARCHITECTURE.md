# Architecture

For how to run the system and where the clips go, see [README.md](README.md).

## 1. Overview: two services, one shared core

```mermaid
flowchart LR
    U["Browser"] <-->|"HTTP :8800"| D["Dashboard service<br/>cafe.dashboard.serve"]
    D <-->|"local connection<br/>start / stop / pause / info / next"| A["Analysis service (GPU)<br/>cafe.analysis.service"]
    A <-->|"process queues"| I["Identity process (CPU)<br/>cafe.analysis.live_direct"]
    F["dashboard/clips and scenes/<br/>frames, calibration, zones"] --> A
    A -->|"finished session"| O["outputs/dashboard/sessions"]
    O --> D
    X["cafe.offline<br/>offline jobs"] --> M["outputs/multicam"]
    F --> X
```

| Part | Role |
|---|---|
| `cafe/analysis` | Processes the four cameras of the clip, makes the decisions and saves the session. The only process that uses the GPU |
| `cafe/dashboard` | Serves the interface and the saved sessions, forwards live requests to the analysis. Does not load Torch |
| `cafe/offline` | Produces result videos with the same core, seeing the whole sequence. Built before the live system; the dashboard does not depend on it and it may be removed later |
| `cafe/tools` (`tools` branch only) | Calibration, zone drawing, clip preparation |
| `cafe/core` | Tracking, identity, statistics and activity code used by all of them |

**Dependency rule:** `core` imports none of the others; `analysis`, `dashboard` and `offline` use only `core`. The only
exception is `tools/run_clip`: it hands the clip it prepares to the offline tracking. The dashboard does not import the
analysis, it only sends messages.

**Lifetime of the services:** the dashboard starts the analysis service on the first "start" request. The service can be
reached only from this computer, with a key generated anew at every launch. When the dashboard closes, so does the service. If
the service crashes, the interface stays up and shows the error; the next "start" launches the service again.

## 2. Live pipeline

```mermaid
flowchart TD
    K["4 cameras, 5 FPS<br/>synchronised frames"] --> P["Pose detection<br/>YOLO26s-pose"]
    P --> R["Appearance vector<br/>OSNet-IBN, 512"]
    R --> T["Tracking per camera<br/>Deep OC-SORT + Relinker"]
    P --> T
    T --> L["Posture<br/>LSTM: sitting / standing"]
    L --> Z["Zones<br/>table, queue, counter, staff"]
    Z --> G["Floor plane from calibration<br/>3D evidence across cameras"]
    G --> N["Identity process<br/>live_tracker: shared number"]
    N --> S["Table and queue decisions<br/>last 30 s"]
    N --> E["Group activity<br/>GAD"]
    S --> E
    S --> Y["Broadcast, 10 s delay<br/>image + boxes + state"]
    E --> Y
    N --> Y
    Y --> W["Dashboard"]
    Y --> C["Session recording"]
```

| Step | Code | Description |
|---|---|---|
| Orchestration | `analysis/session.py` | Threads; pose and ReID are read ahead and overlap with tracking |
| Tracking | `analysis/tracking.py`, `core/tracking/` | Local track, posture and table assignment per camera |
| Number | `analysis/id_link.py`, `analysis/live_direct.py`, `core/multicam/live_tracker.py` | Shared number frame by frame, in a separate process |
| Decisions | `analysis/decisions.py` | Table / queue and activity over the last 30 s, every 10 frames |
| Broadcast | `analysis/composer.py`, `analysis/broadcast.py` | Image and state of the frame, at source speed |
| Recording | `analysis/recording.py`, `core/results/build.py` | Dashboard files of the finished session |

**Why a 10 s delay:** number and table decisions become final after also seeing the 10 s that follow the frame. Short mix-ups
are resolved before they reach the screen.

### Identity across cameras

The cameras are calibrated to a common floor plane. Two kinds of evidence decide whether boxes in two cameras are the same
person:
- **Geometry:** are the body keypoints consistent when triangulated from the two cameras?
- **Appearance:** are the ReID vectors similar?

| Method | When | How |
|---|---|---|
| `live_tracker.py` (`direct`) | Dashboard | Frame by frame; makes the number final within the broadcast delay |
| `windowed_ids.py` (`window`) | API option only | Re-clusters the last 90 s every 10 s |
| `tracklet_ids.py` | Offline | Clusters all local tracks together once the sequence ends (GAEC). The weights are learned from each sequence's own data, without labels |

Staff are found from the venue's appearance registry (`staff.json`) or from the time spent behind the counter; they are not
counted as customers.

### Table and queue rules

- **Table:** a seated person is assigned to a table by the vote of the cameras that see them; the shortest sitting is 5 s.
  After the last person leaves, the table counts as empty only after a short wait (`TABLE_EMPTY_SEC`).
- **Queue:** a person who is not at a table and stays in the queue zone for at least 9 s counts as waiting.

## 3. Offline pipeline

```mermaid
flowchart LR
    A["First pass<br/>pose, ReID, local tracking,<br/>3D evidence"] --> B["Shared identity<br/>tracklet_ids: whole sequence"]
    B --> C["Staff<br/>merging"]
    C --> D["Table and queue<br/>statistics"]
    D --> E["Group activity<br/>GAD"]
    E --> F["tracks.csv, stats/,<br/>activity.csv, videos"]
```

It uses the same models as the live side. The difference is that identities are assigned with knowledge of the end of the clip.

## 4. Group activity

It has two parts: **rules** form the groups, and **GAD** (Group Activity Detection, our own model) predicts what the group at a
table is doing.

```mermaid
flowchart TD
    K["Skeleton of the person<br/>5 FPS"] --> F["Frame features<br/>79 features + 52 validity masks"]
    F --> W["5 s window<br/>25 frames x 131"]
    W --> C["Person encoder<br/>2 x Conv1d + BiLSTM + pooling + FC"]
    C --> H["Person embedding, 128"]
    Q{"Where is the person?"} -->|"at a table"| G["People at the same table = 1 group"]
    Q -->|"in the queue, at least 9 s"| QU["Queueing"]
    Q -->|"neither"| OT["Other"]
    H --> G
    G --> AT["Group head<br/>4-head self-attention + pooling"]
    AT --> PR["Working / Eating / Fighting /<br/>Queueing / Other probabilities"]
    PR --> CM["Fusion of the cameras<br/>weighted by visibility"]
    CM --> SM["Smoothing<br/>a class lasts at least 3 s"]
```

- **Features** (`core/activity/features/`): upper-body points (27), posture and arm geometry (19), motion (7), relation to the
  nearest person (3), temporal summaries (5), legs (18). Values that are not visible are masked.
- **Why attention:** the activity of a group follows from what its members do together; Fighting, for example, is a mutual
  action of two people.
- **Size:** 205,127 parameters. The encoder also has a posture head; in the live and offline flows the posture comes from the
  LSTM.
- **Code:** `core/activity/model.py` (network), `core/activity/groups.py` (shared steps), `analysis/decisions.py` (live),
  `core/activity/report.py` (offline).
- The training code is not in this repo.

**Classes.** The 7 labels of the dataset are reduced to 5 classes:

| Dataset | Our class |
|---|---|
| Working | Working |
| Eating | Eating |
| Fighting | Fighting |
| Queueing, Ordering | Queueing |
| Taking selfie, Individual (not in a group) | Other |

## 5. Results

### Group activity (GAD + grouping rules)

| | Working | Eating | Fighting | Queueing | Other | **Mean** |
|---|---|---|---|---|---|---|
| **F1** | .880 | .782 | .831 | .933 | .920 | **.869** (95%: .859–.879) |

**What does this F1 mean?**
- **F1** is the balanced mean of precision and recall; 1 is perfect. *Precision*: how many of the people labelled "Eating" are
  really eating? *Recall*: how many of the people who are really eating were found?
- **The unit counted** is a 5-second window of one person. In every window, the activity the system gives that person is
  compared with the true one.
- **.869** is the equally weighted mean of the F1 of the five classes; rare classes count as much as common ones.
- **End-to-end grouping is included:** the system also finds who belongs to which group, this is not given.
- **Test data:** 65 clips from venue F and 37 from venue C, four cameras each; they were not used in training.
- **Labels:** the dataset gives activity labels only to people in a group. 300 people who are not in a group were sampled,
  labelled by hand and added to the score with their weights.

Confusion matrix (weighted windows; rows are true, columns are predicted):

| | Working | Eating | Fighting | Queueing | Other |
|---|---|---|---|---|---|
| **Working** | 6614 | 516 | 74 | 27 | 345 |
| **Eating** | 567 | 3727 | 18 | 7 | 229 |
| **Fighting** | 68 | 161 | 2357 | 23 | 251 |
| **Queueing** | 73 | 0 | 7 | 5741 | 570 |
| **Other** | 125 | 580 | 358 | 112 | 14829 |

Among the group classes, the clearest confusion is between Eating and Working.

Keep in mind when reading these results:
- Person boxes and identities were taken from the dataset labels; tracking errors are not part of this score.
- The labels of the 300 people were set by manually approving the model's predictions; the score may be somewhat optimistic.
- The score was measured with the single-camera grouping rules of that time (these rules are no longer in the repo). Today's
  multi-camera flow forms the groups with `table_stats.py`; the end-to-end activity score was not measured in this form.
- One training seed; training and test come from the same two venues.

### Posture (posture head of GAD)

| | Sitting | Standing | Macro F1 |
|---|---|---|---|
| F1 | .951 | .863 | **.907** |

No separate test score is recorded in this repo for the posture LSTM used in the table decisions.

### Identity across cameras

Offline, on the E sequences with ground truth (E_s03 was not used during tuning):

| | E_s01 | E_s02 | E_s03 | Total |
|---|---|---|---|---|
| IDF1 | .952 | .976 | .978 | **.969** |

Live and offline, 12 sequences:

| | Live tracking (v19) | Offline |
|---|---|---|
| Lasting number changes (total) | 71 | 67 |
| Share of cameras showing a different number | .117 | reference (0) |
| IDF1, E sequences with ground truth | about .96 | .97 |
| New number for a person entering mid-clip (40 synthetic cases) | .913, 2 wrong | – |

- The live tracking settings were chosen on these 12 sequences; there is no independent test sequence.
- The disagreement is measured against the offline result, which is not error-free either.
- The measurements use the tracker's own number (`tracker_id` in `outputs/live_ids/*.csv`).

### Speed

About 4–5 frames/s with four cameras together on an RTX 3060 Laptop (the source is 5 frames/s). Loading the models takes extra
time on the first analysis.

### Table segmentation (`best_table_seg.pt`)

Off by default: the tables come from hand-drawn zones. With `python -m cafe.dashboard.serve --table`, `analysis/table_map.py`
runs the model once at session start, merges the detections of 20 frames per camera and matches them to the hand-drawn tables
in the image. The floor plan still uses the hand-drawn tables. The effect on table assignment was not measured.

| Precision | Recall | F1 | mAP50 |
|---|---|---|---|
| .970 | .956 | .96 | .962 |

### Not measured

There are no labels for table occupancy. No separate accuracy score of the pose detection on these sequences is recorded in this
repo.
