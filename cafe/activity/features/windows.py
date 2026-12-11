"""Özellik dosyalarından 25 karelik pencereler üretir; split başına bir .npz yazar.

Pencerenin GT sınıfı, grubu ve posture etiketi ortadaki karedendir. Train'de etiketsiz Individual pencerelerinin
yalnız her INDIV_KEEP'incisi tutulur. data/extra'dan yalnız elle posture etiketli pencereler alınır (posture_only).

    python -m cafe.activity.features.windows
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from cafe import config

W, CENTER = 25, 12
STRIDE = 1
MIN_MATCHED = 13
INDIV_KEEP = 5
N_BASE = 27
INDIV = 7


def clip_windows(feat, post, split, cam, clip, posture_only=False):
    """Bir klibin pencereleri: x (özellik + geçerlilik maskesi), posture, posture_src, cls, meta
    (cam, clip, track, orta kare, posture_only, grup)."""
    track, frame = feat["track"], feat["frame"]
    x = np.concatenate([feat["X"], feat["M"][:, N_BASE:].astype(np.float32)], 1)
    out = defaultdict(list)
    for t in np.unique(track):
        idx = np.where(track == t)[0]
        idx = idx[np.argsort(frame[idx])]
        breaks = np.where(np.diff(frame[idx]) != 6)[0] + 1
        for run in np.split(idx, breaks):
            for k, s in enumerate(range(0, len(run) - W + 1, STRIDE)):
                rows = run[s:s + W]
                c = rows[CENTER]
                if feat["matched"][rows].sum() < MIN_MATCHED:
                    continue
                lab, src = int(post["label"][c]), int(post["source"][c])
                cls = int(feat["cls"][c])
                if posture_only and src != 1:
                    continue
                if not posture_only and split == "train" and cls == INDIV and lab < 0 and k % INDIV_KEEP:
                    continue
                out["x"].append(x[rows])
                out["posture"].append(lab)
                out["posture_src"].append(src)
                out["cls"].append(cls)
                out["meta"].append((cam, clip, int(t), int(frame[c]), int(posture_only), int(feat["group"][c])))
    return out


def padded_windows(feat, cam, clip):
    """Çıkarım için: track'in her satırını ortalayan bir pencere. Track'in dışına taşan kareler boş (geçersiz) satırla
    doldurulur; eğitimdeki gibi en az MIN_MATCHED eşleşmiş kare gerekir. Böylece track'in başı ve sonu da kendi
    penceresini alır. Dönüş: x (n, W, özellik), meta (cam, clip, track, orta kare, 0, -1)."""
    track, frame = feat["track"], feat["frame"]
    x = np.concatenate([feat["X"], feat["M"][:, N_BASE:].astype(np.float32)], 1)
    xs, meta = [], []
    for t in np.unique(track):
        idx = np.where(track == t)[0]
        idx = idx[np.argsort(frame[idx])]
        breaks = np.where(np.diff(frame[idx]) != 6)[0] + 1
        for run in np.split(idx, breaks):
            padded = np.concatenate([np.full(CENTER, -1), run, np.full(W - 1 - CENTER, -1)])
            for c in range(len(run)):
                rows = padded[c:c + W]
                real = rows[rows >= 0]
                if feat["matched"][real].sum() < MIN_MATCHED:
                    continue
                w = np.zeros((W, x.shape[1]), np.float32)
                w[rows >= 0] = x[real]
                xs.append(w)
                meta.append((cam, clip, int(t), int(frame[run[c]]), 0, -1))
    return np.array(xs, np.float32).reshape(-1, W, x.shape[1]), np.array(meta, np.int64).reshape(-1, 6)


def extra_split():
    out = {}
    for path in config.POSTURE_LABELS.glob("*/samples.csv"):
        s = "test" if path.parent.name.endswith("_eval") else "train"
        for r in csv.DictReader(open(path, encoding="utf-8")):
            out[(int(r["cam"]), int(r["clip"]))] = s
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=config.ACTIVITY_DATA)
    p.add_argument("--split", type=Path, default=config.SPLITS / "split.csv")
    a = p.parse_args()
    cams = {"5-8": [5, 6, 7, 8], "17-20": [17, 18, 19, 20]}
    split = {}
    for r in csv.DictReader(open(a.split, encoding="utf-8")):
        for cam in cams[r["place"]]:
            split[(cam, int(r["clip"]))] = r["split"]
    jobs = [(a.data, split, False), (a.data / "extra", extra_split(), True)]
    parts = defaultdict(lambda: defaultdict(list))
    for base, splits, posture_only in jobs:
        for f in sorted((base / "features").glob("*.npz")):
            cam, clip = int(f.stem[3:5]), int(f.stem.split("clip")[1])
            s = splits.get((cam, clip))
            if s not in ("train", "val", "test"):
                continue
            w = clip_windows(np.load(f), np.load(base / "posture" / f.name), s, cam, clip, posture_only)
            for k, v in w.items():
                parts[s][k] += v
    names = list(np.load(next((a.data / "features").glob("*.npz")))["names"])
    names += [f"{n}_valid" for n in names[N_BASE:]]
    for s, d in parts.items():
        np.savez_compressed(
            a.data / f"windows_{s}.npz", x=np.array(d["x"], np.float32), names=np.array(names),
            posture=np.array(d["posture"], np.int8), posture_src=np.array(d["posture_src"], np.int8),
            cls=np.array(d["cls"], np.int8),
            meta=np.array(d["meta"]))
        cls = np.where(np.array(d["meta"])[:, 4] == 1, 0, np.array(d["cls"]))
        post = np.array(d["posture"])
        src = np.array(d["posture_src"])
        print(f"{s:5s} {len(cls):6d} pencere | sınıf " +
              " ".join(f"{n}:{(cls == i).sum()}" for i, n in enumerate(
                  ["", "Queue", "Order", "Eat", "Work", "Fight", "Selfie", "Indiv"]) if i) +
              f" | posture elle {[(post[src == 1] == i).sum() for i in range(2)]} zayıf "
              f"{[(post[src == 2] == i).sum() for i in range(2)]}")


if __name__ == "__main__":
    main()
