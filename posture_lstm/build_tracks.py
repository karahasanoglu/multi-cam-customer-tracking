import argparse
import csv
import pickle
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
import config

GT_NAME = "Cafe_Dataset/evaluation/gt_tracks.txt"
FRAME_NAME = "Cafe_Dataset/Dataset/cafe/{cam}/{clip}/images/frames_{frame}.jpg"
CAMS = {"train": [1, 2, 3, 4, 9, 10, 11, 12, 17, 18, 19, 20, 21, 22, 23, 24], "eval": [5, 6, 7, 8, 13, 14, 15, 16]}
SITTING_CLASSES = {3: "Eating", 4: "Working"}
STANDING_CLASSES = {1: "Queueing", 2: "Ordering"}
INDIVIDUAL = 7
GT_SCALE = 1.5  # GT 1280x720, kareler 1920x1080
WALK_MIN_SHIFT = 0.8  # track boyunca ayak noktasının yer değiştirmesi / kutu boyu
WALK_MAX_HEIGHT_CHANGE = 1.3  # oturup kalkan kişide kutu boyu belirgin değişir
SAMPLES = {"train": ["individual_train", "fighting_selfie_train"], "eval": ["individual_eval", "fighting_selfie_eval"]}
MIN_TRACK_LEN = 3
MATCH_IOU = 0.5
BATCH = 8


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-6)


def read_gt(zf, cams):
    """(cam, clip) -> frame -> [(box, class)]"""
    clips = defaultdict(lambda: defaultdict(list))
    cams = set(cams)
    for line in zf.open(GT_NAME):
        cam, clip, frame, x1, y1, x2, y2, _, cls = line.split()
        cam = int(cam)
        if cam in cams:
            clips[(cam, int(clip))][int(frame)].append(([float(x1), float(y1), float(x2), float(y2)], int(cls)))
    return clips


def link_tracks(frames):
    """Bir klipteki kutuları ardışık kareler arasında IoU ile birleştirir. Dönüş: track listesi, her biri
    [(frame, box, class)]."""
    tracks, active = [], []
    for frame in sorted(frames):
        dets = frames[frame]
        boxes = np.array([d[0] for d in dets])
        matched = set()
        new_active = []
        if active:
            last = np.array([tracks[t][-1][1] for t in active])
            m = iou_matrix(last, boxes)
            rows, cols = linear_sum_assignment(-m)
            for r, c in zip(rows, cols):
                if m[r, c] >= 0.3:
                    tracks[active[r]].append((frame, dets[c][0], dets[c][1]))
                    new_active.append(active[r])
                    matched.add(c)
        for c, (box, cls) in enumerate(dets):
            if c not in matched:
                tracks.append([(frame, box, cls)])
                new_active.append(len(tracks) - 1)
        active = new_active
    return tracks


def prelabel(track):
    """Aktivite sınıfından ön etiket. Dönüş: (etiket, kaynak) veya None."""
    classes = [c for _, _, c in track]
    cls = max(set(classes), key=classes.count)
    if cls in SITTING_CLASSES:
        return "Sitting", SITTING_CLASSES[cls]
    if cls in STANDING_CLASSES:
        return "Standing", STANDING_CLASSES[cls]
    if cls == INDIVIDUAL and len(track) >= 5:
        feet = np.array([[(b[0] + b[2]) / 2, b[3]] for _, b, _ in track])
        heights = np.array([b[3] - b[1] for _, b, _ in track])
        steady = heights.max() / heights.min() <= WALK_MAX_HEIGHT_CHANGE
        if steady and np.linalg.norm(feet[-1] - feet[0]) / np.median(heights) >= WALK_MIN_SHIFT:
            return "Standing", "Walking"
    return None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(SAMPLES), default="train")
    parser.add_argument("--zip", type=Path, required=True, help="Cafe_Dataset.zip")
    return parser.parse_args()


def manual_labels(split):
    """(cam, clip) -> [(frame, kare ölçeğinde kutu, etiket, ön etiket, sınıf)]. Train'de boş etiket yerine ön etiket
    kullanılır, eval'de sadece elle verilen etiket."""
    out = defaultdict(list)
    for name in SAMPLES[split]:
        rows = csv.DictReader(open(HERE.parent / "posture_cls" / name / "samples.csv", newline="", encoding="utf-8"))
        for r in rows:
            label = r["label"] or (r["prelabel"] if split == "train" else "")
            if label in ("Sitting", "Standing"):
                box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
                out[(int(r["cam"]), int(r["clip"]))].append((int(r["frame"]), box, label, r["prelabel"], r["source"]))
    return out


def find_track(tracks, frame, box):
    best, best_iou = None, 0.9
    for i, t in enumerate(tracks):
        for f, b, _ in t:
            if f == frame:
                v = iou_matrix(np.array([[x * GT_SCALE for x in b]]), np.array([box]))[0, 0]
                if v > best_iou:
                    best, best_iou = i, v
    return best


def labeled_tracks(frames, manual):
    """Bir klipteki etiketli track'ler: elle etiketli Individual/Fighting/Selfie'ler ve aktiviteden etiket alanlar."""
    tracks = link_tracks(frames)
    out = {}
    for frame, box, label, pre, source in manual:
        i = find_track(tracks, frame, box)
        if i is not None:
            out[i] = {"label": label, "source": source, "prelabel": pre, "labeled_frame": frame}
    for i, t in enumerate(tracks):
        if i in out or len(t) < MIN_TRACK_LEN:
            continue
        pre = prelabel(t)
        if pre is not None:
            out[i] = {"label": pre[0], "source": pre[1], "prelabel": "", "labeled_frame": None}
    return [dict(info, frames=[f for f, _, _ in tracks[i]], gt_boxes=np.array([b for _, b, _ in tracks[i]]) * GT_SCALE)
            for i, info in out.items() if len(tracks[i]) >= MIN_TRACK_LEN]


def run_pose(pose, zf, cam, clip, frames):
    """Kare -> (kutular, keypoint'ler)."""
    out = {}
    for s in range(0, len(frames), BATCH):
        chunk = frames[s:s + BATCH]
        imgs = [cv2.imdecode(np.frombuffer(zf.read(FRAME_NAME.format(cam=cam, clip=clip, frame=f)), np.uint8),
                             cv2.IMREAD_COLOR) for f in chunk]
        for f, res in zip(chunk, pose.predict(imgs, conf=config.POSE_CONF, imgsz=config.IMGSZ, device=0, verbose=False)):
            kp = res.keypoints.data.cpu().numpy() if res.keypoints is not None else np.zeros((0, 17, 3))
            out[f] = (res.boxes.xyxy.cpu().numpy(), kp)
    return out


def attach_pose(track, poses):
    """Her karede GT kutusuyla en iyi örtüşen pose tespiti; yoksa matched=False."""
    n = len(track["frames"])
    boxes, kpts = np.zeros((n, 4), np.float32), np.zeros((n, 17, 3), np.float32)
    matched = np.zeros(n, bool)
    for i, (f, gt) in enumerate(zip(track["frames"], track["gt_boxes"])):
        det_boxes, det_kpts = poses[f]
        if len(det_boxes):
            m = iou_matrix(gt[None], det_boxes)[0]
            j = int(np.argmax(m))
            if m[j] >= MATCH_IOU:
                boxes[i], kpts[i], matched[i] = det_boxes[j], det_kpts[j], True
        if not matched[i]:
            boxes[i] = gt
    track.update(boxes=boxes, kpts=kpts, matched=matched)


def main():
    args = parse_args()
    zf = zipfile.ZipFile(args.zip)
    manual = manual_labels(args.split)
    print(f"Elle etiketli klip: {len(manual)}. GT okunuyor...")
    clips = read_gt(zf, CAMS[args.split])
    pose = YOLO(str(config.POSE_MODEL))

    out, start = [], time.time()
    keys = sorted(manual)
    for n, key in enumerate(keys, 1):
        cam, clip = key
        tracks = labeled_tracks(clips[key], manual[key])
        if not tracks:
            continue
        poses = run_pose(pose, zf, cam, clip, sorted({f for t in tracks for f in t["frames"]}))
        for t in tracks:
            attach_pose(t, poses)
            out.append(dict(t, cam=cam, clip=clip))
        if n % 50 == 0:
            print(f"  {n}/{len(keys)} klip, {len(out)} track, {time.time() - start:.0f} sn")

    path = HERE / "data" / f"{args.split}.pkl"
    path.parent.mkdir(exist_ok=True)
    pickle.dump(out, open(path, "wb"))
    by = defaultdict(int)
    for t in out:
        by[(t["source"], t["label"])] += 1
    for (source, label), c in sorted(by.items()):
        print(f"  {source:10s} {label:8s} {c}")
    print(f"Track: {len(out)}, pose eşleşme oranı: {np.mean(np.concatenate([t['matched'] for t in out])):.3f}")
    print(f"Çıktı: {path}")


if __name__ == "__main__":
    main()
