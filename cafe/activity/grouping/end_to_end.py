"""Uçtan uca test: masa ve kuyruk bölgesiyle gruplar, GroupNet'i bu gruplarla çalıştırır, GT gruplarla karşılaştırır.

Her pencerenin orta karesinde aynı masada oturanlar (tables.assign) bir gruptur ve grubun GroupNet tahmini üyelerine
verilir. Masada olmayan kişi, kuyruk bölgesinde bekliyorsa Queueing, değilse Other alır. Skor kişi-pencere bazındadır,
etiket kişinin GT sınıfıdır (Selfie ve Individual Other). "gt" satırları aynı GroupNet'in GT gruplarıyla sonucudur
(gruplamanın tavanı). Yumuşatma: kişinin son SMOOTH penceresinin ortalaması. Klip skoru: kişinin klip boyunca ortalama
olasılığı. Sonuç runs/end_to_end.json.

    python -m cafe.activity.grouping.end_to_end
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from cafe.activity.grouping import tables
from cafe.activity.grouping.common import CLASSES, CLS_INDEX, GROUPNET, INDIV_CLS, group_probs, load_groupnet, normalize, sit_probs, \
    smooth
from cafe import config


def per_clip(prob, label, meta):
    """Kişi başına klip boyunca ortalama olasılık: (kişi-klip, sınıf) olasılıkları ve etiketleri."""
    by = defaultdict(list)
    for i, (cam, clip, t) in enumerate(meta[:, :3]):
        by[(cam, clip, t)].append(i)
    idx = list(by.values())
    return np.array([prob[i].mean(0) for i in idx]), np.array([label[i[0]] for i in idx])


def scores(prob, label):
    pred = prob.argmax(1)
    res = {}
    for i, n in enumerate(CLASSES):
        if (label == i).any():
            tp = ((pred == i) & (label == i)).sum()
            p, r = tp / max((pred == i).sum(), 1), tp / (label == i).sum()
            res[n] = float(2 * p * r / max(p + r, 1e-9))
    res["mean_f1"] = float(np.mean([res[n] for n in CLASSES if n in res]))
    res["confusion"] = [[int(((label == i) & (pred == j)).sum()) for j in range(len(CLASSES))]
                        for i in range(len(CLASSES))]
    return res


def predict(net, x, meta, zones, data):
    """Kişi-pencere başına sınıf olasılıkları ve masa ataması."""
    place = tables.assign(meta, sit_probs(net, x), zones, data)
    prob = group_probs(net, x, tables.table_groups(meta, place))
    off = place <= 0
    near = tables.queue_waiting(meta, zones, data)
    prob[off] = 0
    prob[off & near, CLASSES.index("Queueing")] = 1
    prob[off & ~near, CLASSES.index("Other")] = 1
    return prob, place


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=config.ACTIVITY_DATA)
    p.add_argument("--groupnet", type=Path, default=GROUPNET)
    p.add_argument("--out", type=Path, default=config.RUNS / "activity" / "end_to_end.json")
    a = p.parse_args()
    net, mean, std = load_groupnet(a.groupnet)
    d = np.load(a.data / "windows_test.npz")
    keep = d["meta"][:, 4] == 0
    meta, cls = d["meta"][keep], d["cls"][keep]
    x = torch.tensor(normalize(d["x"][keep], mean, std))
    label = np.array([CLS_INDEX[int(c)] for c in cls])

    gt = defaultdict(list)
    for i, (cam, clip, t, f, _, g) in enumerate(meta):
        gt[(cam, clip, -1 - t if cls[i] == INDIV_CLS else g, f)].append(i)
    pred, place = predict(net, x, meta, tables.load_zones(), a.data)
    result = {"at_table": float((place > 0).mean())}
    for name, prob in (("gt", group_probs(net, x, list(gt.values()))), ("pred", pred)):
        result[name] = scores(prob, label)
        result[name + "_smooth"] = scores(smooth(prob, meta), label)
        result[name + "_clip"] = scores(*per_clip(prob, label, meta))
    json.dump(result, open(a.out, "w"), indent=1)

    tags = ["gt", "gt_smooth", "gt_clip", "pred", "pred_smooth", "pred_clip"]
    print(f"test kişi-pencere: {len(label)}, kişi-klip: {int(np.sum(result['pred_clip']['confusion']))}")
    print(f"{'':10s}" + "".join(f"{t:>12s}" for t in tags))
    for n in CLASSES + ["mean_f1"]:
        print(f"{n:10s}" + "".join(f"{result[t][n]:12.3f}" for t in tags))
    for t in ("pred_smooth", "pred_clip"):
        print(f"\n{t} (satır GT, sütun tahmin):")
        print(f"{'':10s}" + "".join(f"{c[:5]:>8s}" for c in CLASSES))
        for n, row in zip(CLASSES, result[t]["confusion"]):
            print(f"{n:10s}" + "".join(f"{v:8d}" for v in row))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
