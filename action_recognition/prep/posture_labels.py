"""pose_5fps satırlarına posture etiketi verir: 0 Sitting, 1 Standing, -1 yok; kaynak 1 elle, 2 zayıf.

Elle: posture_cls kırpıntıları GT kutusuna bağlanır, aynı track'te kutu boyu sabit kaldıkça ±PROPAGATE kareye yayılır.
Zayıf: Eating/Working -> Sitting, Queueing/Ordering -> Standing, kutu boyu sabitse; ayak hızı >= WALK_SPEED olan
Individual da Standing.

    python action_recognition/prep/posture_labels.py [--extra]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "posture_lstm"))
from build_tracks import iou_matrix

SITTING, STANDING = 0, 1
MANUAL, WEAK = 1, 2
LABELS = {"Sitting": SITTING, "Standing": STANDING}
SITTING_CLS = {3, 4}
STANDING_CLS = {1, 2}
INDIVIDUAL = 7
MAX_FRAME_DIFF = 6
MANUAL_IOU = 0.5
PROPAGATE = 10
HEIGHT_TOL = 0.15
WALK_HALF = 7
WALK_SPEED = 0.25
STEADY_HEIGHT = 1.3


def manual_labels():
    """(cam, clip) -> [(frame, kutu, etiket)]"""
    out = defaultdict(list)
    for path in sorted((ROOT.parent / "posture_cls").glob("*/samples.csv")):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            if r["label"] in LABELS:
                box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
                out[(int(r["cam"]), int(r["clip"]))].append((int(r["frame"]), box, LABELS[r["label"]]))
    return out


def track_motion(gt, order):
    """Her satır için ±WALK_HALF çevrede ayak hızı (kutu boyu/sn) ve kutu boyunun sabitliği."""
    h = gt[order, 3] - gt[order, 1]
    foot = np.stack([(gt[order, 0] + gt[order, 2]) / 2, gt[order, 3]], 1)
    speed, steady = np.zeros(len(order)), np.zeros(len(order), bool)
    for i in range(len(order)):
        a, b = max(0, i - WALK_HALF), min(len(order) - 1, i + WALK_HALF)
        if b - a < WALK_HALF:
            continue
        hh = h[a:b + 1]
        speed[i] = np.linalg.norm(foot[b] - foot[a]) / np.median(hh) / ((b - a) * 6 / 29.97)
        steady[i] = hh.max() / hh.min() <= STEADY_HEIGHT
    return speed, steady


def clip_labels(d, manual):
    n = len(d["track"])
    label, source = np.full(n, -1, np.int8), np.zeros(n, np.int8)
    gt, frame, track, cls = d["gt_box"], d["frame"], d["track"], d["cls"]
    h = gt[:, 3] - gt[:, 1]
    speed, steady = np.zeros(n), np.zeros(n, bool)
    for t in np.unique(track):
        order = np.where(track == t)[0]
        order = order[np.argsort(frame[order])]
        speed[order], steady[order] = track_motion(gt, order)

    weak_sit = np.isin(cls, list(SITTING_CLS)) & steady
    weak_stand = np.isin(cls, list(STANDING_CLS)) & steady
    label[weak_sit], source[weak_sit] = SITTING, WEAK
    label[weak_stand], source[weak_stand] = STANDING, WEAK

    for f, box, lab in manual:
        diff = np.abs(frame - f)
        if diff.min() > MAX_FRAME_DIFF:
            continue
        near = np.where(diff == diff.min())[0]
        iou = iou_matrix(np.array([box]), gt[near])[0]
        if iou.max() < MANUAL_IOU:
            continue
        j = near[np.argmax(iou)]
        same = np.where((track == track[j]) & (np.abs(frame - frame[j]) <= PROPAGATE * 6)
                        & (np.abs(h / h[j] - 1) <= HEIGHT_TOL))[0]
        label[same], source[same] = lab, MANUAL

    moving = steady & (speed >= WALK_SPEED) & (label == -1) & (cls == INDIVIDUAL)
    label[moving], source[moving] = STANDING, WEAK
    return label, source


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    base = a.data / "extra" if a.extra else a.data
    out = base / "posture"
    out.mkdir(parents=True, exist_ok=True)
    manual = manual_labels()
    counts = defaultdict(int)
    for f in sorted((base / "pose_5fps").glob("*.npz")):
        cam, clip = int(f.stem[3:5]), int(f.stem.split("clip")[1])
        label, source = clip_labels(np.load(f), manual.get((cam, clip), []))
        np.savez_compressed(out / f.name, label=label, source=source)
        for lab, src in zip(label, source):
            counts[(int(src), int(lab))] += 1
    names = {SITTING: "Sitting", STANDING: "Standing"}
    for src, s in ((MANUAL, "elle"), (WEAK, "zayıf")):
        print(f"{s:6s}", {names[l]: counts[(src, l)] for l in names})
    print("etiketsiz", counts[(0, -1)])


if __name__ == "__main__":
    main()
