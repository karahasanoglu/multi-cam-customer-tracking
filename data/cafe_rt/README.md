# cafe_rt: Café test subset

Sequences of consecutive clips selected from `Cafe_Dataset.zip`. 5 FPS (29.97 / 6), 1920x1080; frame `i` is the same moment
in every camera of a sequence.

| Sequence | Venue | Cameras | GT | Note |
|---|---|---|---|---|
| E_s01, E_s02, E_s03 | E | 13–16 | yes (`gt_fixed.txt`, `xcam_gt.json`) | 9 clips (~60 s) |
| E_r01 – E_r05 | E | 13–16 | no | ~2 min excerpts (599 frames); label-free QA measurement |
| F_s01, F_s02, F_s03 | F | 5–8 | yes (`gt_fixed.txt`) | 9 clips (~60 s); no calibration |
| E_k01 – E_k04 | E | 15–16 | no | 22 clips (~2.5 min); cameras rotated relative to E_s01 |

**The frames of the dashboard clips are not here** but under `cafe/dashboard/clips/`; only the labels of E_s02 and E_s03 are
here. Clip ranges of all sequences: [README](../../README.md#venues-cameras-and-clip-ranges).

## Structure

```
sequences/<seq>/
  clip_map.csv        frame,clip,orig_frame,camXX,... (e.g. cam13,cam14,cam15,cam16; E_s/F_s/E_k)
  xcam_gt.json        cross-camera identity matching GT (E_s01–E_s03 only)
  camXX/
    frames/           frames (not in the repo; built with cafe/tools/rebuild_sequence/ on the `tools` branch)
    gt/gt.txt         MOT format: frame,id,x,y,w,h,1,1,1 (pixels)
    gt/gt_fixed.txt   GT in which people split at clip boundaries are joined
    activity.csv      frame,id,group,class_id,class_name
```

Zones (`zones.json`), camera models and shared table numbers are not in the data but under `scenes/<venue>/<seq>/`.
The `E_r01–E_r05` excerpts are created with `cafe/tools/make_clips/` (`tools` branch) as one mp4 per camera; the repo holds
only `data/clips/<seq>/clip_map.csv`.

Classes: 1 Queueing, 2 Ordering, 3 Eating/Drinking, 4 Working/Studying, 5 Fighting, 6 TakingSelfie, 7 Individual.

## Good to know

- The venue letters are the same as in the paper: A 1–4, B 9–12, C 17–20, D 21–24, E 13–16, F 5–8.
- Café has no person identity column: within a clip the identity is the row order, and identities were linked across clip
  boundaries with IoU; 62 verified splits are joined in `gt_fixed.txt`.
- Cross-camera identity GT (`xcam_gt.json`) exists only for `E_s01`, `E_s02` and `E_s03`; `E_r01–E_r05`, `E_k01–E_k04` and
  `F_s01–F_s03` have none (`tests/data/e_s01_identities.json`, on the `tests` branch, is a manual label of 7 people for
  validating the calibration of `E_s01`).
- Activity labels are per clip; there are no sit-down / stand-up labels.
