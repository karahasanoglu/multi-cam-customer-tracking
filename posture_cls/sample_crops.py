from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ZIP_PATH = Path(r"C:/Users/emira/OneDrive/Desktop/Cafe_Dataset.zip")
GT_NAME = "Cafe_Dataset/evaluation/gt_tracks.txt"
FRAME_NAME = "Cafe_Dataset/Dataset/cafe/{cam}/{clip}/images/frames_{frame}.jpg"

CAMS = {
    "train": [1, 2, 3, 4, 9, 10, 11, 12, 17, 18, 19, 20, 21, 22, 23, 24],
    "eval": [5, 6, 7, 8, 13, 14, 15, 16],
}
SITTING_CLASSES = {3: "Eating", 4: "Working"}
STANDING_CLASSES = {1: "Queueing", 2: "Ordering"}
INDIVIDUAL = 7

GT_SCALE = 1.5  # GT 1280x720, kareler 1920x1080
MIN_BOX_H = 80  # GT ölçeğinde piksel
WALK_MIN_SHIFT = 0.8  # track boyunca ayak noktasının yer değiştirmesi / kutu boyu
WALK_MAX_HEIGHT_CHANGE = 1.3  # oturup kalkan kişide kutu boyu belirgin değişir
CROP_PAD = 0.15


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
    """Bir klipteki kutuları ardışık kareler arasında IoU ile birleştirir. Dönüş: track listesi, her biri [(frame, box, class)]."""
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




def balanced_pick(items, n, key, rng):
    """Gruplardan sırayla birer tane alarak n öğe seçer; tek bir kamera ya da kaynak baskın olmasın."""
    groups = defaultdict(list)
    for it in items:
        groups[key(it)].append(it)
    for g in groups.values():
        rng.shuffle(g)
    picked = []
    while len(picked) < n and any(groups.values()):
        for k in sorted(groups):
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop())
    return picked


def crop_window(box, w=1920, h=1080):
    """Kare koordinatlarındaki kutu için kırpma penceresi: (x0, y0, x1, y1)."""
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * CROP_PAD, (y2 - y1) * CROP_PAD
    return int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(w, x2 + px)), int(min(h, y2 + py))


def box_in_crop(row):
    """samples.csv satırındaki kişi kutusunun kırpma içindeki konumu."""
    box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    x0, y0, _, _ = crop_window(box)
    return box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0




