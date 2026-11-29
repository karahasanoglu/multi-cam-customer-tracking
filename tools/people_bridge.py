"""Kişi köprüsü: aynı karede birden çok kamerada görülen aynı kişinin vücut noktaları kalibrasyon bağlantı noktası olur.

cam13/14 ile cam15/16 arasında sabit ortak nokta azdır; aynı anda iki kamerada görünen bir kişi ise iki görüntüyü aynı
3B noktada bağlar (Xu ve ark., CVPR 2021: ReID ile eşlenmiş kişilerden geniş açılı çok kamera kalibrasyonu).

- Kimlik: outputs/global_ids/<seq>/clusters.csv (ReID kümeleri), kutu ve yerel kimlik: 1. geçiş önbelleği.
- Elle etiketlenmiş kişilerin (tests/data/e_s01_identities.json) kümeleri dışarıda bırakılır; doğrulamada kalırlar.
- Her `--step` karede bir poz modeli çalıştırılır, önbellek kutularıyla IoU >= 0,5 eşlenir.
- Omuz ortası (iki omuz güveni >= 0,5): S noktası (yüksekliği bilinmiyor, önden ve arkadan aynı nokta).
- Ayak bileği ortası (masada oturmuyor, iki bilek güveni >= 0,5, kutu alt kenara değmiyor): F noktası (zemin).
- Gözlem ağırlığı `--weight` (varsayılan 0,5); kutu ve iskelet gürültüsü sabit landmark'lardan büyüktür.

Çıktı: configs/<seq>_people_bridge.json (bundle_calib.py ve validate_calib.py otomatik okur)."""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config

CAMS = [13, 14, 15, 16]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9)


def resolve(alias, key):
    while key in alias:
        key = alias[key]
    return key


def match(box, entries):
    best = max(((iou(box, b), lid) for lid, b in entries), default=(0, None))
    return best[1] if best[0] >= .5 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--step", type=int, default=5)
    p.add_argument("--weight", type=float, default=.5)
    a = p.parse_args()
    cache = config.OUT_DIR / "global_ids" / f"{a.seq}_{'_'.join(map(str, CAMS))}_cache.pkl"
    frames_log, tracks, alias, _, sizes = pickle.load(open(cache, "rb"))
    gid = {}
    for r in csv.DictReader(open(config.OUT_DIR / "global_ids" / a.seq / "clusters.csv")):
        for m in r["members"].split():
            c, l = m[3:].split(":")
            gid[(int(c), int(l))] = int(r["global_id"])
    held_out = set()
    labels = json.loads((ROOT / "tests" / "data" / "e_s01_identities.json").read_text(encoding="utf-8"))
    for refs in labels["people"].values():
        for cam, frame, *box in refs:
            lid = match(box, frames_log[frame - 1].get(cam, []))
            if lid is not None and resolve(alias, (cam, lid)) in gid:
                held_out.add(gid[resolve(alias, (cam, lid))])
    seated = {k: {f for f, t in zip(r["frames"], r["tables"]) if t is not None} for k, r in tracks.items()}
    model = YOLO(str(config.POSE_MODEL))
    device = 0 if torch.cuda.is_available() else "cpu"
    paths = {c: sorted((config.DATA_DIR / a.seq / f"cam{c:02d}" / "frames").glob("*.jpg")) for c in CAMS}
    points = []
    for frame in range(1, len(frames_log) + 1, a.step):
        seen = {}
        for c in CAMS:
            image = cv2.imread(str(paths[c][frame - 1]))
            res = model.predict(image, conf=.3, imgsz=config.IMGSZ, device=device, verbose=False)[0]
            if res.keypoints is None or not len(res.boxes):
                continue
            w, h = sizes[c]
            for box, kp in zip(res.boxes.xyxy.cpu().numpy(), res.keypoints.data.cpu().numpy()):
                lid = match(box, frames_log[frame - 1].get(c, []))
                if lid is None:
                    continue
                key = resolve(alias, (c, lid))
                g = gid.get(key)
                if g is None or g in held_out:
                    continue
                entry = seen.setdefault(g, {}).setdefault(c, {})
                if (kp[5:7, 2] >= .5).all():
                    entry["omuz"] = kp[5:7, :2].mean(0)
                standing = frame not in seated.get((c, lid), ()) and box[3] < h - 3
                if standing and (kp[15:17, 2] >= .5).all():
                    entry["ayak"] = kp[15:17, :2].mean(0)
        for g, by_cam in seen.items():
            for part, kind in (("omuz", "S"), ("ayak", "F")):
                obs = {str(c): [round(float(v), 1) for v in e[part]] for c, e in by_cam.items() if part in e}
                if len(obs) >= 2:
                    points.append({"name": f"kisi{g}_f{frame}_{part}", "type": kind, "source": "people",
                                   "weight": a.weight, "obs": obs})
    out = config.ROOT / "configs" / f"{a.seq}_people_bridge.json"
    out.write_text(json.dumps({"sequence": a.seq, "held_out_global_ids": sorted(held_out), "step": a.step,
                               "points": points}, indent=1), encoding="utf-8")
    pairs = {}
    for pt in points:
        cams = sorted(pt["obs"])
        for i in range(len(cams)):
            for j in range(i + 1, len(cams)):
                pairs[f"{cams[i]}-{cams[j]}"] = pairs.get(f"{cams[i]}-{cams[j]}", 0) + 1
    print(f"dışarıda bırakılan kümeler {sorted(held_out)}; {len(points)} nokta "
          f"({sum(p['type'] == 'F' for p in points)} ayak, {sum(p['type'] == 'S' for p in points)} omuz)")
    print("kamera çifti başına:", dict(sorted(pairs.items())))
    print(out)


if __name__ == "__main__":
    main()
