"""BoxMOT ReID modellerini etiketli kişilerde karşılaştırır ve iz vektörlerini kaydeder.

run_global_ids.py önbelleğindeki kutular kullanılır, algılama tekrar çalışmaz. Her model için her izin iyi
kırpıntılarından (örtülmemiş, kenara değmeyen, yeterince büyük; --step karede bir) ortalama vektör çıkarılır.
Etiketli kişilerin (tests/data/e_s01_identities.json) farklı kameralardaki izleri arasında:
- AUC: aynı kişi çiftinin benzerliği farklı kişi çiftininkinden büyük olma oranı,
- karşı AUC: yalnız karşılıklı bakan kameralar (13/14 ↔ 15/16).
Vektörler outputs/global_ids/features_<model>.npz dosyasına yazılır (run_global_ids.py --features ile kullanılır).
Ayrıca iz başına en net N kırpıntının vektörleri galeri olarak kaydedilir (puan = kutu yüksekliği x Laplacian
varyansı) ve AUC galeri benzerliğiyle (en iyi 3 çiftin ortalaması) de raporlanır."""
import argparse
import heapq
import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from reid import ReID
from run_global_ids import good_crops, resolve

MODELS = ["osnet_x1_0_cafe.pt", "osnet_x1_0_msmt17.pt", "osnet_ain_x1_0_msmt17.pt", "osnet_ibn_x1_0_msmt17.pt",
          "lmbn_n_market.pt"]
FAR = {(13, 15), (13, 16), (14, 15), (14, 16)}
GALLERY_N = 10
TIE = __import__("itertools").count()
TOP_K = 3


def sharpness(img, box):
    x1, y1, x2, y2 = (int(max(0, v)) for v in box)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9)


def encoder(name):
    if name == "osnet_x1_0_cafe.pt":
        model = ReID(0 if torch.cuda.is_available() else "cpu")
        return lambda img, boxes: model(img, np.asarray(boxes, float))
    from boxmot.reid.backends.pytorch_backend import PyTorchBackend
    backend = PyTorchBackend(ROOT / "models" / name, torch.device("cuda" if torch.cuda.is_available() else "cpu"), False)

    def run(img, boxes):
        f = np.asarray(backend.get_features(np.asarray(boxes, float), img), dtype=np.float64)
        return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
    return run


def labeled_keys(frames_log, alias, labels):
    people = {}
    for name, refs in labels["people"].items():
        for cam, frame, *box in refs:
            cands = [(iou(box, b), lid) for lid, b in frames_log[frame - 1].get(cam, [])]
            if cands and max(cands)[0] >= .5:
                people.setdefault(name, set()).add(resolve(alias, (cam, max(cands)[1])))
    return people


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return float((np.array(pos)[:, None] > np.array(neg)[None]).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--step", type=int, default=3)
    p.add_argument("--models", nargs="+", default=MODELS)
    a = p.parse_args()
    cache = config.OUT_DIR / "global_ids" / f"{a.seq}_{'_'.join(map(str, a.cams))}_cache.pkl"
    frames_log, _, alias, _, sizes = pickle.load(open(cache, "rb"))
    labels = json.load(open(ROOT / "tests" / "data" / "e_s01_identities.json", encoding="utf-8"))
    people = labeled_keys(frames_log, alias, labels)
    owner = {k: n for n, keys in people.items() for k in keys}
    print("etiketli izler:", {n: sorted(k) for n, k in people.items()})
    for name in a.models:
        run = encoder(name)
        sums, galleries = {}, {}
        for idx in range(1, len(frames_log) + 1, a.step):
            for cam in a.cams:
                entries = frames_log[idx - 1].get(cam, [])
                if not entries:
                    continue
                boxes = [b for _, b in entries]
                ok = good_crops(boxes, sizes[cam])
                pick = [(lid, b) for (lid, b), g in zip(entries, ok) if g]
                if not pick:
                    continue
                img = cv2.imread(str(config.DATA_DIR / a.seq / f"cam{cam:02d}" / "frames" / f"{idx:06d}.jpg"))
                for (lid, b), f in zip(pick, run(img, [b for _, b in pick])):
                    key = resolve(alias, (cam, lid))
                    s = sums.setdefault(key, [np.zeros_like(f), 0])
                    s[0] += f; s[1] += 1
                    heap = galleries.setdefault(key, [])
                    item = ((b[3] - b[1]) * sharpness(img, b), next(TIE), f)
                    (heapq.heappush if len(heap) < GALLERY_N else heapq.heappushpop)(heap, item)
        # İyi kırpıntısı örneklenmemiş izler: her karedeki bütün kırpıntılarına geri dön.
        missing = {resolve(alias, (cam, lid)) for log in frames_log for cam in a.cams
                   for lid, _ in log.get(cam, [])} - set(sums)
        for idx in range(1, len(frames_log) + 1):
            for cam in a.cams:
                pick = [(lid, b) for lid, b in frames_log[idx - 1].get(cam, []) if resolve(alias, (cam, lid)) in missing]
                if not pick:
                    continue
                img = cv2.imread(str(config.DATA_DIR / a.seq / f"cam{cam:02d}" / "frames" / f"{idx:06d}.jpg"))
                for (lid, _), f in zip(pick, run(img, [b for _, b in pick])):
                    s = sums.setdefault(resolve(alias, (cam, lid)), [np.zeros_like(f), 0])
                    s[0] += f; s[1] += 1
        keys = sorted(sums)
        feats = np.stack([sums[k][0] / sums[k][1] for k in keys])
        feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
        gal = np.zeros((len(keys), GALLERY_N, feats.shape[1]))
        gal_n = np.zeros(len(keys), int)
        for i, k in enumerate(keys):
            vecs = [f for _, _, f in sorted(galleries.get(k, []), reverse=True)] or [feats[i]]
            gal[i, :len(vecs)] = vecs
            gal_n[i] = len(vecs)
        np.savez(config.OUT_DIR / "global_ids" / f"features_{Path(name).stem}.npz", keys=np.array(keys), feats=feats,
                 gallery=gal, gallery_n=gal_n)
        index = {k: i for i, k in enumerate(keys)}
        def gallery_sim(i, j):
            pairs = np.sort((gal[i, :gal_n[i]] @ gal[j, :gal_n[j]].T).ravel())
            return float(pairs[-TOP_K:].mean())

        for mode in ("ortalama", "galeri"):
            report(name, mode, owner, index, lambda i, j: float(feats[i] @ feats[j]) if mode == "ortalama"
                   else gallery_sim(i, j))


def report(name, mode, owner, index, similarity):
        pos, neg, pos_far, neg_far = [], [], [], []
        for x, y in combinations([k for k in owner if k in index], 2):
            if x[0] == y[0]:
                continue
            s = similarity(index[x], index[y])
            same = owner[x] == owner[y]
            (pos if same else neg).append(s)
            if tuple(sorted((x[0], y[0]))) in FAR:
                (pos_far if same else neg_far).append(s)
        print(f"{name:28s} {mode:8s} AUC {auc(pos, neg):.3f}  karşı AUC {auc(pos_far, neg_far):.3f}  "
              f"aynı {np.mean(pos):.2f}  farklı {np.mean(neg):.2f}  (çift {len(pos)}/{len(neg)})")


if __name__ == "__main__":
    main()
