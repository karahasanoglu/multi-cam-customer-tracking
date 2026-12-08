"""Masa, kasa ve kuyruk bölgesi çizimlerinin kontrol paftası: kamera başına bir görüntü, her satır bir dönem, sütunlar dönemden eşit
aralıklı klip kareleri; poligonlar her karenin üstüne çizilir. Dönem içinde masa yer değiştirmişse buradan görülür.

Çıktı: data/tables/check/camXX.jpg

    python action_recognition/tables/check_sheet.py [--cols 6]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tables"
TILE_W, TILE_H = 480, 270
COLORS = [(87, 192, 64), (59, 212, 255), (255, 146, 77), (222, 118, 255), (107, 107, 255), (255, 255, 102),
          (77, 200, 200), (180, 180, 180)]
COUNTER_COLOR = (43, 146, 255)
QUEUE_COLOR = (255, 255, 255)


def tile(path, tables, counter, queue, label):
    img = cv2.resize(cv2.imread(str(path)), (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
    over = img.copy()
    for i, poly in enumerate(tables):
        pts = np.int32([[x * TILE_W, y * TILE_H] for x, y in poly])
        cv2.fillPoly(over, [pts], COLORS[i % len(COLORS)])
    img = cv2.addWeighted(over, 0.3, img, 0.7, 0)
    for i, poly in enumerate(tables):
        pts = np.int32([[x * TILE_W, y * TILE_H] for x, y in poly])
        cv2.polylines(img, [pts], True, COLORS[i % len(COLORS)], 2)
        cx, cy = pts.mean(0).astype(int)
        cv2.putText(img, str(i + 1), (cx - 6, cy + 6), 0, 0.6, (0, 0, 0), 3)
        cv2.putText(img, str(i + 1), (cx - 6, cy + 6), 0, 0.6, (255, 255, 255), 1)
    for i, poly in enumerate(counter):
        pts = np.int32([[x * TILE_W, y * TILE_H] for x, y in poly])
        cv2.polylines(img, [pts], True, COUNTER_COLOR, 3)
        cx, cy = pts.mean(0).astype(int)
        cv2.putText(img, f"K{i + 1}", (cx - 10, cy + 6), 0, 0.6, (0, 0, 0), 3)
        cv2.putText(img, f"K{i + 1}", (cx - 10, cy + 6), 0, 0.6, COUNTER_COLOR, 1)
    for i, poly in enumerate(queue):
        pts = np.int32([[x * TILE_W, y * TILE_H] for x, y in poly])
        cv2.polylines(img, [pts], True, QUEUE_COLOR, 2)
        cx, cy = pts.mean(0).astype(int)
        cv2.putText(img, f"Q{i + 1}", (cx - 10, cy + 6), 0, 0.6, (0, 0, 0), 3)
        cv2.putText(img, f"Q{i + 1}", (cx - 10, cy + 6), 0, 0.6, QUEUE_COLOR, 1)
    cv2.rectangle(img, (0, 0), (TILE_W, 24), (0, 0, 0), -1)
    cv2.putText(img, label, (6, 17), 0, 0.5, (255, 255, 255), 1)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cols", type=int, default=6)
    a = p.parse_args()
    segments = json.load(open(DATA / "segments.json", encoding="utf-8"))["segments"]
    ann = json.load(open(Path(__file__).with_name("annotations.json"), encoding="utf-8"))
    out = DATA / "check"
    out.mkdir(exist_ok=True)
    by_cam = defaultdict(list)
    for s in segments:
        by_cam[s["cam"]].append(s)
    for cam, segs in by_cam.items():
        rows = []
        for s in segs:
            tables, counter, queue = (ann.get(s["id"], {}).get(k, []) for k in ("tables", "counter", "queue_zone"))
            idx = np.unique(np.linspace(0, len(s["clips"]) - 1, a.cols).round().astype(int))
            tiles = [tile(DATA / "frames" / f"cam{cam:02d}_clip{s['clips'][k]}.jpg", tables, counter, queue,
                          f"{s['id']}  klip {s['clips'][k]}  ({len(tables)} masa, {len(counter)} kasa)") for k in idx]
            tiles += [np.zeros_like(tiles[0])] * (a.cols - len(tiles))
            rows.append(np.hstack(tiles))
        path = out / f"cam{cam:02d}.jpg"
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(path)


if __name__ == "__main__":
    main()
