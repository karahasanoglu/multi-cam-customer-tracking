"""Çok kameralı çıktılarda ortak kimliğin (global_id) tutarlılığı.

- Kamera başına: global_id, o kameranın GT'sine (gt_fixed.txt) göre tek kamera izi gibi ölçülür (IDF1, IDSW). Bir
  kişinin global kimliği kamera içinde değişirse IDSW artar; bir kimlik iki kişiye verilirse IDF1 düşer.
- Kameralar arası (yalnız D_s01): elle doğrulanmış kişilerin (tests/data/d_s01_identities.json) bütün görüşleri aynı
  global kimliği almış mı; iki kişi aynı kimliği almış mı.
- Çakışma: aynı kamerada aynı karede iki kutunun aynı global kimliği taşıması (olanaksız).

    python -m cafe.tools.eval_global outputs/multicam/D_s01_cam13_cam14_cam15_cam16 ...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from cafe import config
from cafe.tools.eval_mot import iou, metrics, read_boxes, score

IDENTITIES = ROOT / "tests" / "data" / "d_s01_identities.json"


def camera_scores(seq, t):
    out = {}
    for cam, rows in t.groupby("camera"):
        gt_path = config.DATA_DIR / seq / f"cam{cam:02d}" / "gt" / "gt_fixed.txt"
        if not gt_path.exists():
            continue
        gt = read_boxes(gt_path, 0, 1, lambda r: [float(r[2]), float(r[3]), float(r[2]) + float(r[4]),
                                                  float(r[3]) + float(r[5])])
        pred = {}
        for f, g in rows.groupby("frame"):
            pred[int(f)] = [(int(r.global_id), [r.x1, r.y1, r.x2, r.y2]) for r in g.itertuples()]
        out[int(cam)] = score(gt, pred)
    return out


def cross_camera(t):
    """(tutarlı kişi, etiketli kişi, iki kişinin paylaştığı kimlik sayısı)"""
    people = json.loads(IDENTITIES.read_text(encoding="utf-8"))["people"]
    found = {}
    for name, views in people.items():
        gids = []
        for cam, frame, *box in views:
            rows = t[(t.camera == cam) & (t.frame == frame)]
            if rows.empty:
                gids.append(None); continue
            m = iou(np.array([box]), rows[["x1", "y1", "x2", "y2"]].to_numpy())[0]
            gids.append(int(rows.global_id.iloc[int(m.argmax())]) if m.max() >= .5 else None)
        found[name] = gids
    consistent = sum(None not in g and len(set(g)) == 1 for g in found.values())
    owners = {}
    for name, g in found.items():
        for gid in set(g) - {None}:
            owners.setdefault(gid, set()).add(name)
    shared = sum(len(v) > 1 for v in owners.values())
    return consistent, len(found), shared, found


def evaluate(run):
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    seq = meta["sequence"]
    t = pd.read_csv(run / "tracks.csv").dropna(subset=["global_id"])   # boş: kimliksiz kutu
    scores = camera_scores(seq, t)
    clash = int(t.groupby(["frame", "camera", "global_id"]).size().gt(1).sum())
    cross = cross_camera(t) if seq == "D_s01" else None
    return seq, scores, clash, cross, meta.get("global_ids")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    total = np.zeros(5)
    print(f"{'çıktı':45s} {'IDF1':>6s} {'IDSW':>5s} {'çakışma':>8s} {'kimlik':>6s}  kameralar arası")
    has_gt = False
    for run in a.runs:
        seq, scores, clash, cross, n_ids = evaluate(run)
        if scores:
            has_gt = True
            s = sum(scores.values(), np.zeros(5))
            total += s
            idf1, _, idsw = metrics(s)
            idf1_s, idsw_s = f"{idf1:6.3f}", f"{idsw:5d}"
        else:
            idf1_s, idsw_s = f"{'-':>6s}", f"{'-':>5s}"
        n_ids_s = f"{n_ids:6d}" if n_ids is not None else f"{'-':>6s}"
        extra = f"{cross[0]}/{cross[1]} tutarlı, {cross[2]} paylaşılan" if cross else ""
        print(f"{run.name:45s} {idf1_s} {idsw_s} {clash:8d} {n_ids_s}  {extra}")
        if a.verbose:
            for cam, sc in scores.items():
                print(f"    cam{cam}: IDF1 {metrics(sc)[0]:.3f} IDSW {metrics(sc)[2]}")
            if cross:
                print("    ", cross[3])
    if len(a.runs) > 1 and has_gt:
        idf1, _, idsw = metrics(total)
        print(f"{'toplam':45s} {idf1:6.3f} {idsw:5d}")


if __name__ == "__main__":
    main()
