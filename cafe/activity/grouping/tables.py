"""Masa ve kuyruk bölgesi: kim hangi masada oturuyor, kimin ayağı kuyruk bölgesinde.

Masa, kasa ve kuyruk bölgesi poligonları scenes/activity/annotations.json'dan (görüş dönemi başına elle çizilmiş, [0, 1]
normalize). Ayna çokgenleri scenes/activity/mirrors.json'dan okunur. Masa üyeliği her takip
için kuyruk, oturma kanıtı ve fiziksel kalkış hareketine göre doğrulanır.
Posture, pencerenin GroupNet posture tahminidir; kutu ve keypoint'ler pose_5fps'ten.
"""
import json
from collections import defaultdict

import numpy as np

from cafe import config
from cafe.activity.grouping.table_transition import Membership
from cafe.activity.grouping.queue_wait import waiting_rows

ANNOTATIONS = config.ACTIVITY_ZONES
MIRRORS = config.ACTIVITY_MIRRORS
FRAME_W, FRAME_H = 1920, 1080
NONE = -1


def load_zones(path=ANNOTATIONS, mirrors=MIRRORS):
    """(cam, clip) -> {"table": {masa no: poligon}, "counter": [poligon], "queue_zone": [poligon], "mirror": [poligon]}
    piksel koordinatında (cafe/tracking/zones.py biçimi). Ayna çokgenleri mirrors.json'dan (görüş dönemi -> çokgenler)."""
    px = lambda p: np.float32([[x * FRAME_W, y * FRAME_H] for x, y in p])  # noqa: E731
    mirror = json.load(open(mirrors, encoding="utf-8")) if mirrors.exists() else {}
    out = {}
    for name, seg in json.load(open(path, encoding="utf-8")).items():
        zones = {"table": {i + 1: px(p) for i, p in enumerate(seg["tables"])},
                 "counter": [px(p) for p in seg.get("counter", [])],
                 "queue_zone": [px(p) for p in seg.get("queue_zone", [])],
                 "mirror": [px(p) for p in mirror.get(name, [])]}
        for clip in seg["clips"]:
            out[(seg["cam"], clip)] = zones
    return out


def pose_rows(data, cam, clip):
    """data: veri klasörü (pose_5fps/<cam>_<clip>.npz okunur) ya da bellekteki {(cam, clip): pose} sözlüğü."""
    pose = data[(cam, clip)] if isinstance(data, dict) else np.load(data / "pose_5fps" / f"cam{cam:02d}_clip{clip}.npz")
    return pose, {(int(t), int(f)): k for k, (t, f) in enumerate(zip(pose["track"], pose["frame"]))}


def by_clip(meta):
    out = defaultdict(list)
    for i, (cam, clip) in enumerate(meta[:, :2]):
        out[(int(cam), int(clip))].append(i)
    return out


def assign(meta, sit_prob, zones_of, data):
    """Return the confirmed table at each window's centre frame."""
    out = np.full(len(meta), NONE, np.int64)
    for key, indices in by_clip(meta).items():
        zones = zones_of.get(key)
        if zones is None or not zones["table"]:
            continue
        pose, rows = pose_rows(data, *key)
        idx = np.asarray(indices)
        idx = idx[np.lexsort((meta[idx, 3], meta[idx, 2]))]
        last_track = None
        for i in idx:
            track, frame = map(int, meta[i, 2:4])
            if track != last_track:
                state, last_track = Membership(), track
            k = rows.get((track, frame))
            matched = k is not None and pose["matched"][k]
            box = pose["det_box"][k] if matched else None
            kpts = pose["kpts"][k] if matched else None
            table = state.observe(frame, zones, box, kpts, float(sit_prob[i]))
            out[i] = NONE if table is None else table
    return out


def queue_waiting(meta, zones_of, data):
    """Return a queue label for windows belonging to a confirmed wait."""
    out = np.zeros(len(meta), dtype=bool)
    for key, indices in by_clip(meta).items():
        zones = zones_of.get(key)
        if not zones or not zones["queue_zone"]:
            continue
        pose, _ = pose_rows(data, *key)
        waiting = waiting_rows(pose, zones["queue_zone"])
        out[indices] = [tuple(map(int, meta[i, 2:4])) in waiting for i in indices]
    return out


def table_groups(meta, place):
    """Aynı orta karede aynı masadaki pencereler bir grup: pencere indeks listeleri."""
    groups = defaultdict(list)
    for i, (cam, clip, _, f) in enumerate(meta[:, :4]):
        if place[i] > 0:
            groups[(int(cam), int(clip), int(f), int(place[i]))].append(i)
    return list(groups.values())
