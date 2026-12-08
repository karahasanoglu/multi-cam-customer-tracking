"""Masa ve kuyruk bölgesi: kim hangi masada oturuyor, kimin ayağı kuyruk bölgesinde.

Masa, kasa ve kuyruk bölgesi poligonları tables/annotations.json'dan (görüş dönemi başına elle çizilmiş, [0, 1]
normalize). Masaya atanma ana koddaki TableState'tir (src/zones.py): oturan kişi kutu merkezine en yakın masaya girer,
kalkış kanıtı gelene kadar kalır; ek olarak STAND_SEC boyunca kesintisiz ayakta kalan masadan düşer. Kutusu kasaya değen
ve bacakları görünmeyen kişi oturuyor sayılmaz (tezgâh arkasındaki ayaktaki kişiye posture Sitting diyebiliyor).
Posture, pencerenin GroupNet posture tahminidir; kutu ve keypoint'ler pose_5fps'ten.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT.parent / "src"))  # sonda: src/common.py grouping/common.py'yi gölgelemesin
import config  # noqa: E402
from zones import TableState, at_counter, legs_hidden  # noqa: E402

ANNOTATIONS = ROOT / "tables" / "annotations.json"
FRAME_W, FRAME_H = 1920, 1080
SIT = 0.5
STAND_SEC = 2.0
NONE = -1


def load_zones(path=ANNOTATIONS):
    """(cam, clip) -> {"table": {masa no: poligon}, "counter": [poligon], "queue_zone": [poligon]} piksel koordinatında
    (src/zones.py biçimi)."""
    px = lambda p: np.float32([[x * FRAME_W, y * FRAME_H] for x, y in p])  # noqa: E731
    out = {}
    for seg in json.load(open(path, encoding="utf-8")).values():
        zones = {"table": {i + 1: px(p) for i, p in enumerate(seg["tables"])},
                 "counter": [px(p) for p in seg.get("counter", [])],
                 "queue_zone": [px(p) for p in seg.get("queue_zone", [])]}
        for clip in seg["clips"]:
            out[(seg["cam"], clip)] = zones
    return out


def pose_rows(data, cam, clip):
    pose = np.load(data / "pose_5fps" / f"cam{cam:02d}_clip{clip}.npz")
    return pose, {(int(t), int(f)): k for k, (t, f) in enumerate(zip(pose["track"], pose["frame"]))}


def by_clip(meta):
    out = defaultdict(list)
    for i, (cam, clip) in enumerate(meta[:, :2]):
        out[(int(cam), int(clip))].append(i)
    return out


def assign(meta, sit_prob, zones_of, data):
    """Her pencerenin orta karesinde kişinin masası (>= 1) ya da NONE. meta: (cam, clip, track, frame, ...)."""
    leave_frames = max(1, round(config.TABLE_LEAVE_SEC * config.FPS))
    stand_frames = max(1, round(STAND_SEC * config.FPS))
    out = np.full(len(meta), NONE, np.int64)
    for (cam, clip), idx in by_clip(meta).items():
        zones = zones_of.get((cam, clip))
        if zones is None or not zones["table"]:
            continue
        pose, row = pose_rows(data, cam, clip)
        idx = np.array(idx)
        idx = idx[np.lexsort((meta[idx, 3], meta[idx, 2]))]
        state, last, standing = None, None, 0
        for i in idx:
            t, f = int(meta[i, 2]), int(meta[i, 3])
            if t != last:
                state, last, standing = TableState(leave_frames), t, 0
            k = row.get((t, f))
            sitting = sit_prob[i] >= SIT
            if k is not None and pose["matched"][k]:
                box, kpts = pose["det_box"][k], pose["kpts"][k]
                sitting = sitting and not (at_counter(zones, box) and legs_hidden(kpts))
                state(zones, box, kpts, "Sitting" if sitting else "Standing")
            standing = 0 if sitting else standing + 1
            if standing >= stand_frames:
                state.table = None
            out[i] = NONE if state.table is None else state.table
    return out


def in_queue_zone(meta, zones_of, data):
    """Pencerenin orta karesinde ayak noktası (kutu alt orta) kuyruk bölgesinin içinde mi (sınır dahil)."""
    out = np.zeros(len(meta), bool)
    for (cam, clip), idx in by_clip(meta).items():
        zones = zones_of.get((cam, clip))
        if not zones or not zones["queue_zone"]:
            continue
        pose, row = pose_rows(data, cam, clip)
        for i in idx:
            k = row.get((int(meta[i, 2]), int(meta[i, 3])))
            if k is not None and pose["matched"][k]:
                b = pose["det_box"][k]
                foot = (float((b[0] + b[2]) / 2), float(b[3]))
                out[i] = any(cv2.pointPolygonTest(p, foot, False) >= 0 for p in zones["queue_zone"])
    return out


def table_groups(meta, place):
    """Aynı orta karede aynı masadaki pencereler bir grup: pencere indeks listeleri."""
    groups = defaultdict(list)
    for i, (cam, clip, _, f) in enumerate(meta[:, :4]):
        if place[i] > 0:
            groups[(int(cam), int(clip), int(f), int(place[i]))].append(i)
    return list(groups.values())
