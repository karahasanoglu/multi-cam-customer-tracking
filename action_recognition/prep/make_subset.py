"""Kamera 5-8 ve 17-20'den senkron, sınıf dengeli klip alt kümesini seçer.

    python action_recognition/prep/make_subset.py --zip "C:/.../Cafe_Dataset.zip"
"""
import argparse
import csv
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT_NAME = "Cafe_Dataset/evaluation/gt_tracks.txt"
PLACES = {"5-8": [5, 6, 7, 8], "17-20": [17, 18, 19, 20]}
CLASSES = {1: "Queueing", 2: "Ordering", 3: "Eating", 4: "Working", 5: "Fighting", 6: "Selfie"}
RARE = ["Queueing", "Ordering", "Eating"]
COMMON = ["Fighting", "Working", "Selfie"]
MAX_RATIO = 1.2


def group_counts(zf):
    place_of = {c: p for p, cams in PLACES.items() for c in cams}
    groups = defaultdict(set)
    for line in zf.open(GT_NAME):
        cam, clip, _, _, _, _, _, group, cls = line.split()
        cam, cls = int(cam), int(cls)
        if cam in place_of:
            gs = groups[(place_of[cam], int(clip), cam)]
            if cls in CLASSES:
                gs.add((int(group), cls))
    out = defaultdict(dict)
    for (place, clip, cam), gs in groups.items():
        out[(place, clip)][cam] = Counter(CLASSES[cls] for _, cls in gs)
    return out


def select(counts):
    synced = {k: sum(v.values(), Counter()) for k, v in counts.items() if len(v) == len(PLACES[k[0]])}
    keys = sorted(synced)
    chosen = [k for k in keys if any(synced[k][c] for c in RARE)]
    total = sum((synced[k] for k in chosen), Counter())
    cap = MAX_RATIO * max(total[c] for c in RARE)
    for k in sorted((k for k in keys if k not in chosen), key=lambda k: (-sum(synced[k].values()), k)):
        if all(total[c] + synced[k][c] <= cap for c in COMMON):
            chosen.append(k)
            total += synced[k]
    return sorted(chosen), synced, total


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "splits" / "subset.csv")
    a = p.parse_args()
    with zipfile.ZipFile(a.zip) as zf:
        chosen, synced, total = select(group_counts(zf))
    names = list(CLASSES.values())
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["place", "clip", *names])
        for place, clip in chosen:
            w.writerow([place, clip, *(synced[(place, clip)][n] for n in names)])
    print(f"{len(synced)} senkron klipten {len(chosen)} seçildi -> {a.out}")
    print("Grup sayıları:", {n: total[n] for n in names})


if __name__ == "__main__":
    main()
