"""Ortak kimlik çıktısını elle doğrulanmış kişilere göre ölçer (tests/data/e_s01_identities.json).

Her etiket kutusu, aynı kare ve kameradaki çıktı kutusuna IoU >= 0,5 ile eşlenir. Raporlanan değerler:
- yanlış birleşme: iki farklı etiketli kişinin aynı global ID'yi alması,
- doğru bağ: aynı kişinin iki kamerada aynı global ID'yi alması (kamera çifti sayısı),
- bölünme: aynı kişinin iki kamerada farklı global ID'ler alması (kamera çifti sayısı)."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", type=Path, default=ROOT / "outputs" / "global_ids" / "E_s01" / "tracks.csv")
    p.add_argument("--labels", type=Path, default=ROOT / "tests" / "data" / "e_s01_identities.json")
    a = p.parse_args()
    rows = {}
    for r in csv.DictReader(open(a.tracks)):
        rows.setdefault((int(r["frame"]), int(r["camera"])), []).append(
            ([float(r[k]) for k in ("x1", "y1", "x2", "y2")], r["global_id"] or None))
    people = json.load(open(a.labels, encoding="utf-8"))["people"]
    found = {}
    for name, refs in people.items():
        for cam, frame, *box in refs:
            best = max(((iou(box, b), g) for b, g in rows.get((frame, cam), [])), key=lambda x: x[0], default=(0, None))
            found.setdefault(name, {})[cam] = best[1] if best[0] >= .5 else None
            print(f"{name:10s} cam{cam}: G{best[1]} (IoU {best[0]:.2f})")
    owners = {}
    for name, cams in found.items():
        for g in cams.values():
            if g:
                owners.setdefault(g, set()).add(name)
    wrong = {g: n for g, n in owners.items() if len(n) > 1}
    good = split = 0
    for cams in found.values():
        for (_, g1), (_, g2) in combinations(cams.items(), 2):
            if g1 and g2:
                good += g1 == g2
                split += g1 != g2
    print(f"\nyanlış birleşme: {len(wrong)} {wrong or ''}\ndoğru kamera çifti bağı: {good}\nbölünme (kamera çifti): {split}")


if __name__ == "__main__":
    main()
