import json

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from cafe import config
from cafe.core.video import frame_path

FRAMES = 20
BATCH = 4
IMGSZ = 1024
CONF = .25
SAME_IOU = .5
MIN_SUPPORT = .2
MIN_PIXEL = .5
MAX_COVERED = .5
MATCH_IOU = .3
W, H = 640, 360

OUT = config.OUT_DIR / "table_maps"
DRAWN, FROM_MODEL, KEPT = (255, 160, 0), (60, 200, 60), (0, 140, 255)
_MAPS = {}


def raster(polys, size):
    masks = np.zeros((len(polys), H, W), np.uint8)
    for mask, poly in zip(masks, polys):
        cv2.fillPoly(mask, [np.round(np.asarray(poly, float) * (W / size[0], H / size[1])).astype(np.int32)], 1)
    return masks.reshape(len(polys), -1).astype(np.float32)


def overlap(a, b):
    inter = a @ b.T
    area_a, area_b = a.sum(1)[:, None], b.sum(1)[None]
    return inter / np.maximum(1, area_a + area_b - inter), inter / np.maximum(1, np.minimum(area_a, area_b))


def merge(frames, masks, total):
    iou = overlap(masks, masks)[0]
    left, found = list(range(len(masks))), []
    while left:
        same = iou[np.ix_(left, left)] >= SAME_IOU
        best = int(np.argmax(same.sum(1)))
        group = [left[j] for j in np.flatnonzero(same[best])] or [left[best]]
        support = len(set(frames[group].tolist())) / total
        if support >= MIN_SUPPORT:
            found.append((support, (masks[group].mean(0) >= MIN_PIXEL).astype(np.float32)))
        left = [j for j in left if j not in set(group)]
    kept = []
    for _, mask in sorted(found, key=lambda f: -f[0]):
        if mask.sum() and all(overlap(mask[None], k[None])[1][0, 0] < MAX_COVERED for k in kept):
            kept.append(mask)
    return kept


def outline(mask, size):
    contours = cv2.findContours(mask.reshape(H, W).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    points = cv2.approxPolyDP(hull, 1.5, True).reshape(-1, 2)
    if len(points) < 3:
        return None
    return ((points + .5) * (size[0] / W, size[1] / H)).astype(np.float32)


def sample_images(seq, cam, total):
    last = min(total, max(1, round(config.LIVE_LAG_SEC * config.FPS)))
    numbers = np.unique(np.linspace(1, last, FRAMES).round().astype(int))
    images = (cv2.imread(str(frame_path(seq, cam, n))) for n in numbers)
    return [image for image in images if image is not None]


def find_tables(model, images, size, device):
    frames, polys, confs = [], [], []
    for start in range(0, len(images), BATCH):
        results = model.predict(images[start:start + BATCH], imgsz=IMGSZ, conf=CONF, device=device, verbose=False)
        for k, result in enumerate(results, start):
            if result.masks is None:
                continue
            for conf, poly in zip(result.boxes.conf.tolist(), result.masks.xy):
                if len(poly) > 2:
                    frames.append(k)
                    polys.append(poly)
                    confs.append(conf)
    if not polys:
        return []
    order = np.argsort(-np.asarray(confs), kind="stable")
    masks = raster([polys[i] for i in order], size)
    outlines = (outline(mask, size) for mask in merge(np.asarray(frames)[order], masks, len(images)))
    return [poly for poly in outlines if poly is not None]


def match(found, drawn, size):
    if not found or not drawn:
        return {}
    names = list(drawn)
    iou = overlap(raster([drawn[t] for t in names], size), raster(found, size))[0]
    rows, cols = linear_sum_assignment(-iou)
    return {names[r]: found[c] for r, c in zip(rows, cols) if iou[r, c] >= MATCH_IOU}


def keep_drawn(seq, cam):
    data = json.loads(config.zones_path(seq, cam).read_text(encoding="utf-8"))
    return {zone["id"] for zone in data["zones"] if zone["type"] == "table" and zone.get("keep_drawn")}


def save_preview(seq, cam, image, drawn, matched):
    folder = OUT / seq
    folder.mkdir(parents=True, exist_ok=True)
    view = image.copy()
    for table, poly in drawn.items():
        cv2.polylines(view, [np.round(poly).astype(np.int32)], True, DRAWN if table in matched else KEPT, 2, cv2.LINE_AA)
    for table, poly in matched.items():
        cv2.polylines(view, [np.round(poly).astype(np.int32)], True, FROM_MODEL, 3, cv2.LINE_AA)
    cv2.imwrite(str(folder / f"cam{cam:02d}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 85])


def build(seq, cams, sizes, areas, total, device):
    model, maps = YOLO(str(config.TABLE_MODEL)), {}
    for c in cams:
        drawn = areas[c].get("table", {})
        images = sample_images(seq, c, total)
        if not drawn or not images:
            maps[c] = {}
            continue
        matched, kept = match(find_tables(model, images, sizes[c], device), drawn, sizes[c]), keep_drawn(seq, c)
        maps[c] = {t: poly for t, poly in matched.items() if t not in kept}
        save_preview(seq, c, images[len(images) // 2], drawn, maps[c])
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return maps


def apply(seq, cams, sizes, areas, total, device):
    key = seq, tuple(cams)
    if key not in _MAPS:
        _MAPS[key] = build(seq, cams, sizes, areas, total, device)
    maps = _MAPS[key]
    updated = {c: {**areas[c], "table": {**areas[c]["table"], **maps[c]}} if areas[c].get("table") else areas[c]
               for c in cams}
    source = {"found": sum(len(maps[c]) for c in cams), "total": sum(len(areas[c].get("table", {})) for c in cams)}
    print(f"{seq}: {source['found']}/{source['total']} table outlines from the model, the rest hand-drawn", flush=True)
    return updated, source
