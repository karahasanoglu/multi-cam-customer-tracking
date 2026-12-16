"""Kameralar arası eşleşme modelini (cafe/multicam/pair_model.json) kameralar arası GT'den öğrenir.

Her çıktı klasöründe run_multicam'in çevrimdışı modda yazdığı evidence.pkl, tracks.csv ve run.json bulunmalı; GT
data/cafe_rt/sequences/<seq>/xcam_gt.json (bkz. cafe/tools/eval_xcam.py). Her yerel iz (düğüm) kutularının çoğunluğunun
eşlendiği GT kişisiyle etiketlenir (en az PURITY saflıkla); iki düğüm aynı kişiyse olumlu, değilse olumsuz örnektir.
Model sınıf dengeli lojistik regresyondur (5 özellik, bkz. cafe/multicam/tracklet_ids.py).

Önce her sekans diğerleriyle eğitilip kendisinde denenir (birini dışarıda bırak) ve kameralar arası IDF1 yazdırılır;
--write verilirse bütün sekanslarla eğitilen model kaydedilir.

    python -m cafe.tools.fit_pair_model outputs/multicam/D_s01_cam13_cam14_cam15_cam16 ... [--bias 1.0] [--write]
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
from cafe.multicam import tracklet_ids as ti
from cafe.tools.eval_xcam import evaluate, iou_matrix, load_gt, seq_of

PURITY = .9          # eğitim örneği için düğümün kutularının en az bu payı aynı kişide
MIN_TOGETHER = 8     # eğitim örneği için en az birlikte görülme karesi


def load_run(run):
    run = Path(run)
    seq = seq_of(run)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(run / "tracks.csv")
    return dict(seq=seq, rows=rows, relabels=meta.get("relabels", []), scene_cuts=meta.get("scene_cuts", []),
                evidence=ti.Evidence.load_run(run),
                gt=load_gt(ROOT, None, seq)[0])


def cuts_of(r):
    tracks = set(r["evidence"].frames) | set(zip(r["rows"].camera, r["rows"].local_id))
    return ti.node_cuts(r["evidence"], r["relabels"], r["scene_cuts"], tracks)


def node_people(r):
    """{düğüm: (kişi, saflık)}: kutuları GT ile eşleyip her düğümün çoğunluk kişisi."""
    node = ti.node_of(cuts_of(r))
    counts = defaultdict(Counter)
    for (cam, frame), group in r["rows"].groupby(["camera", "frame"]):
        G = r["gt"].get((cam, frame), [])
        if not G:
            continue
        M = iou_matrix([b for _, b in G], group[["x1", "y1", "x2", "y2"]].to_numpy())
        for a, b in zip(*linear_sum_assignment(-M)):
            if M[a, b] >= .5 and G[a][0] is not None:
                counts[node(cam, group.local_id.iloc[b], frame)][G[a][0]] += 1
    return {k: (c.most_common(1)[0][0], c.most_common(1)[0][1] / sum(c.values())) for k, c in counts.items()}


def samples(r):
    feats, _ = ti.pair_features(r["evidence"], cuts_of(r))
    people = node_people(r)
    X, y = [], []
    for (a, b), (f, n) in feats.items():
        if n < MIN_TOGETHER or a not in people or b not in people:
            continue
        if people[a][1] < PURITY or people[b][1] < PURITY:
            continue
        X.append(f); y.append(int(people[a][0] == people[b][0]))
    return np.array(X), np.array(y)


def fit(runs_data, C):
    X = np.concatenate([d["X"] for d in runs_data]); y = np.concatenate([d["y"] for d in runs_data])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X, y)
    return dict(features=list(ti.FEATURES), coef=clf.coef_[0].round(6).tolist(),
                intercept=round(float(clf.intercept_[0]), 6), samples=int(len(y)), positives=int(y.sum()))


def score(r, model):
    gid, _ = ti.assign(r["rows"], r["evidence"], model, r["relabels"], r["scene_cuts"])
    pred = defaultdict(list)
    for cam, frame, g, *box in zip(r["rows"].camera, r["rows"].frame, gid, r["rows"].x1, r["rows"].y1, r["rows"].x2,
                                   r["rows"].y2):
        if g != ti.NO_ID:
            pred[(cam, frame)].append((g, box))
    return evaluate(r["gt"], pred)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--bias", type=float, default=1.0, help="kenar ağırlığına eklenen sabit (birleştirmeye yatkınlık)")
    p.add_argument("--C", type=float, default=1.0, help="lojistik regresyonun düzenleme tersi")
    p.add_argument("--write", action="store_true", help=f"modeli {ti.MODEL_PATH} dosyasına yaz")
    a = p.parse_args()
    data = []
    for run in a.runs:
        r = load_run(run)
        r["X"], r["y"] = samples(r)
        print(f"{r['seq']}: {len(r['y'])} örnek, {int(r['y'].sum())} aynı kişi")
        data.append(r)
    loo, tot = {}, Counter()
    for i, r in enumerate(data):
        model = fit([d for j, d in enumerate(data) if j != i], a.C) | dict(bias=a.bias)
        res = score(r, model)
        loo[r["seq"]] = round(res["idf1"], 4)
        tot["idtp"] += res["idtp"]; tot["n"] += res["n_gt"] + res["n_pred"]
        print(f"{r['seq']} (diğerleriyle eğitildi): kameralar arası IDF1 {res['idf1']:.3f}, "
              f"iki kişiyi karıştıran kimlik {len(res['mix'])}")
    total = 2 * tot["idtp"] / max(tot["n"], 1)
    print(f"birini dışarıda bırak, toplam: {total:.3f}")
    model = fit(data, a.C) | dict(bias=a.bias)
    model = dict(note="Kameralar arası eşleşme modeli: aynı kişi log-oranı = coef · özellikler + intercept + bias "
                      "(bkz. cafe/multicam/tracklet_ids.py). cafe/tools/fit_pair_model.py ile üretildi.",
                 **model, trained_on=[r["seq"] for r in data], leave_one_out_idf1=loo | dict(total=round(total, 4)))
    print(json.dumps({k: model[k] for k in ("coef", "intercept", "bias")}))
    if a.write:
        ti.MODEL_PATH.write_text(json.dumps(model, indent=1, ensure_ascii=False), encoding="utf-8")
        print(ti.MODEL_PATH)


if __name__ == "__main__":
    main()
