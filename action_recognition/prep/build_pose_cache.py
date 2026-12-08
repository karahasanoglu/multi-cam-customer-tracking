"""Alt kümedeki her (kamera, klip) için pose çıkarır, GT kişilerine eşler ve klip başına .npz yazar.

Kimlik, gt_tracks.txt'de kare içindeki satır sırasıdır. Eşleme: IoU >= MATCH_IOU ya da tespitin MATCH_INSIDE'ı GT
kutusunun içinde; Macar eşlemesi yalnız IoU'ya göre sıralar. --extra, alt kümede olmayan elle posture etiketli klipleri
işler.

    python action_recognition/prep/build_pose_cache.py --zip "C:/.../Cafe_Dataset.zip" [--extra]
"""
import argparse
import csv
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "src"))
sys.path.insert(0, str(ROOT.parent / "posture_lstm"))
import config
from build_tracks import FRAME_NAME, GT_NAME, GT_SCALE, iou_matrix
from posture_labels import manual_labels

PLACES = {"5-8": [5, 6, 7, 8], "17-20": [17, 18, 19, 20]}
MATCH_IOU = 0.5
MATCH_INSIDE = 0.7
BATCH = 8


def read_gt(zf, wanted):
    """(cam, clip) -> frame -> [(track, kutu, sınıf, grup)]"""
    clips = defaultdict(lambda: defaultdict(list))
    rows = defaultdict(int)
    for line in zf.open(GT_NAME):
        cam, clip, frame, x1, y1, x2, y2, group, cls = line.split()
        key = (int(cam), int(clip))
        if key not in wanted:
            continue
        frame = int(frame)
        track = rows[(key, frame)]
        rows[(key, frame)] += 1
        box = [float(v) * GT_SCALE for v in (x1, y1, x2, y2)]
        if box[2] > box[0] and box[3] > box[1]:
            clips[key][frame].append((track, box, int(cls), int(group)))
    return clips


def run_pose(model, zf, names, cam, clip, frames):
    frames = [f for f in frames if FRAME_NAME.format(cam=cam, clip=clip, frame=f) in names]
    out = {}
    for s in range(0, len(frames), BATCH):
        chunk = frames[s:s + BATCH]
        imgs = [cv2.imdecode(np.frombuffer(zf.read(FRAME_NAME.format(cam=cam, clip=clip, frame=f)), np.uint8),
                             cv2.IMREAD_COLOR) for f in chunk]
        for f, res in zip(chunk, model.predict(imgs, conf=config.POSE_CONF, imgsz=config.IMGSZ, device=0,
                                               verbose=False)):
            kp = res.keypoints.data.cpu().numpy() if res.keypoints is not None else np.zeros((0, 17, 3))
            out[f] = (res.boxes.xyxy.cpu().numpy(), kp)
    return out


def match_scores(gt, det):
    iou = iou_matrix(gt, det)
    x1 = np.maximum(gt[:, None, 0], det[None, :, 0])
    y1 = np.maximum(gt[:, None, 1], det[None, :, 1])
    x2 = np.minimum(gt[:, None, 2], det[None, :, 2])
    y2 = np.minimum(gt[:, None, 3], det[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    inside = inter / ((det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1]))[None, :]
    return np.where((iou >= MATCH_IOU) | (inside >= MATCH_INSIDE), iou, 0)


def build_rows(gt_by_frame, poses):
    rows = defaultdict(list)
    for frame, items in sorted(gt_by_frame.items()):
        if frame not in poses:
            continue
        det_boxes, det_kpts = poses[frame]
        gt = np.array([b for _, b, _, _ in items])
        match = {}
        if len(det_boxes):
            score = match_scores(gt, det_boxes)
            for r, c in zip(*linear_sum_assignment(-score)):
                if score[r, c] > 0:
                    match[r] = c
        for r, (t, box, cls, group) in enumerate(items):
            c = match.get(r)
            rows["track"].append(t)
            rows["frame"].append(frame)
            rows["gt_box"].append(box)
            rows["det_box"].append(det_boxes[c] if c is not None else box)
            rows["kpts"].append(det_kpts[c] if c is not None else np.zeros((17, 3)))
            rows["matched"].append(c is not None)
            rows["cls"].append(cls)
            rows["group"].append(group)
    dtypes = {"track": np.int16, "frame": np.int16, "gt_box": np.float32, "det_box": np.float32,
              "kpts": np.float32, "matched": bool, "cls": np.int8, "group": np.int8}
    return {k: np.asarray(v, dtypes[k]) for k, v in rows.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--subset", type=Path, default=ROOT / "splits" / "subset.csv")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--limit", type=int, help="ilk N klip")
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    clips = [(r["place"], int(r["clip"])) for r in csv.DictReader(open(a.subset, encoding="utf-8"))]
    if a.limit:
        first = [next(c for c in clips if c[0] == place) for place in PLACES]
        clips = (first + [c for c in clips if c not in first])[:a.limit]
    jobs = [(cam, clip) for place, clip in clips for cam in PLACES[place]]
    out = a.data / "pose_cache"
    if a.extra:
        jobs = sorted(set(manual_labels()) - set(jobs))
        out = a.data / "extra" / "pose_cache"
    out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (out / f"cam{j[0]:02d}_clip{j[1]}.npz").exists()]
    print(f"{len(jobs)} (kamera, klip), {len(jobs) - len(todo)} zaten var")

    zf = zipfile.ZipFile(a.zip)
    gt = read_gt(zf, set(todo))
    names = set(zf.namelist())
    model = YOLO(str(config.POSE_MODEL))
    start, n_frames, n_matched, n_rows = time.time(), 0, 0, 0
    for i, (cam, clip) in enumerate(todo, 1):
        poses = run_pose(model, zf, names, cam, clip, sorted(gt[(cam, clip)]))
        rows = build_rows(gt[(cam, clip)], poses)
        np.savez_compressed(out / f"cam{cam:02d}_clip{clip}.npz", **rows)
        n_frames += len(poses)
        n_rows += len(rows["track"])
        n_matched += int(rows["matched"].sum())
        if i % 20 == 0 or i == len(todo):
            el = time.time() - start
            print(f"  {i}/{len(todo)}  {n_frames / el:.1f} kare/sn  eşleşme %{100 * n_matched / max(n_rows, 1):.1f}  "
                  f"kalan ~{el / i * (len(todo) - i) / 60:.0f} dk")


if __name__ == "__main__":
    main()
