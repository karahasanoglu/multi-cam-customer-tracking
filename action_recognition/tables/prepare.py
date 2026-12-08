"""Masa çizimi için kamera başına görüş dönemlerini bulur ve dönem karelerini hazırlar.

Kameralar kayıt oturumları arasında kayıyor (klip içinde kayma yok). Her klibin ilk karesi bir önceki klibin ilk
karesiyle ORB + RANSAC benzerlik dönüşümüyle karşılaştırılır; görüntü merkezi SHIFT_PX'ten fazla kayarsa yeni dönem
başlar. Her dönem için klip karelerinin medyanı (kişiler çoğunlukla silinir) arka plan olarak yazılır.

Çıktı (data/tables/): frames/camXX_clipN.jpg, frames/camXX_sK_bg.jpg, segments.json

    python action_recognition/tables/prepare.py --zip "C:/.../Cafe_Dataset.zip"
"""
import argparse
import csv
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLACES = {"5-8": [5, 6, 7, 8], "17-20": [17, 18, 19, 20]}
W, H = 960, 540
SHIFT_PX = 5.0
MEDIAN_MAX = 25
PATTERN = re.compile(r"Cafe_Dataset/Dataset/cafe/(\d+)/(\d+)/images/frames_(\d+)\.jpg$")
FRAME = "Cafe_Dataset/Dataset/cafe/{cam}/{clip}/images/frames_{frame}.jpg"

orb = cv2.ORB_create(3000)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def center_shift(a, b):
    """İki gri kare arasında görüntü merkezinin kayması (px); eşleşme yoksa inf."""
    (ka, da), (kb, db) = orb.detectAndCompute(a, None), orb.detectAndCompute(b, None)
    if da is None or db is None:
        return float("inf")
    good = [m[0] for m in matcher.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 20:
        return float("inf")
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    M, _ = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None:
        return float("inf")
    c = np.array([W / 2, H / 2, 1.0])
    return float(np.linalg.norm(M @ c - c[:2]))


def first_frames(zf, wanted):
    first = {}
    for n in zf.namelist():
        m = PATTERN.search(n)
        if m:
            key, f = (int(m[1]), int(m[2])), int(m[3])
            if key in wanted and f < first.get(key, 1 << 30):
                first[key] = f
    return first


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--subset", type=Path, default=ROOT / "splits" / "subset.csv")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "tables")
    a = p.parse_args()
    frames_dir = a.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    clips = [(r["place"], int(r["clip"])) for r in csv.DictReader(open(a.subset, encoding="utf-8"))]
    wanted = {(cam, clip) for place, clip in clips for cam in PLACES[place]}
    zf = zipfile.ZipFile(a.zip)
    first = first_frames(zf, wanted)
    by_cam = defaultdict(list)
    for cam, clip in sorted(first):
        by_cam[cam].append(clip)

    segments = []
    for cam, cam_clips in by_cam.items():
        groups, prev = [], None
        for clip in cam_clips:
            path = frames_dir / f"cam{cam:02d}_clip{clip}.jpg"
            if path.exists():
                img = cv2.imread(str(path))
            else:
                raw = np.frombuffer(zf.read(FRAME.format(cam=cam, clip=clip, frame=first[(cam, clip)])), np.uint8)
                img = cv2.resize(cv2.imdecode(raw, cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            shift = center_shift(gray, prev) if prev is not None else float("inf")
            if shift > SHIFT_PX:
                groups.append([])
            groups[-1].append(clip)
            prev = gray
        for k, seg in enumerate(groups):
            pick = seg[:: max(1, len(seg) // MEDIAN_MAX)][:MEDIAN_MAX]
            stack = np.stack([cv2.imread(str(frames_dir / f"cam{cam:02d}_clip{c}.jpg")) for c in pick])
            cv2.imwrite(str(frames_dir / f"cam{cam:02d}_s{k}_bg.jpg"), np.median(stack, 0).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            segments.append({"id": f"cam{cam:02d}_s{k}", "cam": cam, "clips": seg})
        print(f"cam{cam:02d}: {len(groups)} dönem " + " ".join(f"[{g[0]}-{g[-1]}]" for g in groups), flush=True)

    json.dump({"width": W, "height": H, "segments": segments}, open(a.out / "segments.json", "w"), indent=1)
    print(f"{len(segments)} dönem -> {a.out / 'segments.json'}")


if __name__ == "__main__":
    main()
