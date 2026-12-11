"""Nihai test skoru: GT grup üyeleri GT etiketiyle, GT Individual'lar örneklem etiketiyle (labels/indiv_sample.json).

Veri seti aktiviteyi yalnız gruplara verir; grupta olmayan kişi aktivite yapıyor olsa da Individual'dır. Sistem kişi
başına tahmin ettiği için Individual'lar test kişi-kliplerinden tabakalı rastgele örneklemle etiketlendi. Her örneklem
kişi-klibinin pencereleri tabaka ağırlığıyla (N_tabaka / geçerli n_tabaka) sayılır; örneklem dışı Individual'lar skora
girmez, Unsure etiketliler de. Tahmin end_to_end.py ile aynıdır (masa + kuyruk bölgesi gruplaması, son SMOOTH pencere
yumuşatması). Güven aralığı: tabaka içinde kişi-klip bootstrap (yalnız örneklem belirsizliği). Sonuç runs/final.json.

    python -m cafe.activity.grouping.final_score
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from cafe.activity.grouping import tables
from cafe.activity.grouping.common import CLASSES, CLS_INDEX, GROUPNET, INDIV_CLS, load_groupnet, normalize, smooth
from cafe.activity.grouping.end_to_end import predict
from cafe import config

SAMPLE = config.LABELS / "indiv_sample.json"


def weighted_scores(pred, label, w):
    res = {}
    for i, n in enumerate(CLASSES):
        tp = w[(pred == i) & (label == i)].sum()
        p, r = tp / max(w[pred == i].sum(), 1e-9), tp / max(w[label == i].sum(), 1e-9)
        res[n] = float(2 * p * r / max(p + r, 1e-9))
    res["mean_f1"] = float(np.mean([res[n] for n in CLASSES]))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=config.ACTIVITY_DATA)
    p.add_argument("--groupnet", type=Path, default=GROUPNET)
    p.add_argument("--sample", type=Path, default=SAMPLE)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--out", type=Path, default=config.RUNS / "activity" / "final.json")
    a = p.parse_args()

    net, mean, std = load_groupnet(a.groupnet)
    d = np.load(a.data / "windows_test.npz")
    keep = d["meta"][:, 4] == 0
    meta, cls = d["meta"][keep], d["cls"][keep]
    x = torch.tensor(normalize(d["x"][keep], mean, std))
    prob, _ = predict(net, x, meta, tables.load_zones(), a.data)
    pred = smooth(prob, meta).argmax(1)

    sample = json.load(open(a.sample, encoding="utf-8"))
    n_total = {s: v["N"] for s, v in sample["design"].items()}
    valid = {(s["cam"], s["clip"], s["track"]): s for s in sample["samples"] if s["label"] in CLASSES}
    n_valid = Counter(s["stratum"] for s in valid.values())

    label = np.array([CLS_INDEX[int(c)] for c in cls])
    group = cls != INDIV_CLS
    windows = defaultdict(list)  # örneklem kişi-klibi -> pencereleri
    for i in np.where(~group)[0]:
        k = tuple(int(v) for v in meta[i, :3])
        if k in valid:
            windows[k].append(i)
            label[i] = CLASSES.index(valid[k]["label"])
    weight = {k: n_total[s["stratum"]] / n_valid[s["stratum"]] for k, s in valid.items()}

    def score(keys):
        idx = np.concatenate([np.where(group)[0]] + [np.array(windows[k]) for k in keys])
        w = np.concatenate([np.ones(group.sum())] + [np.full(len(windows[k]), weight[k]) for k in keys])
        return weighted_scores(pred[idx], label[idx], w), idx, w

    keys = list(windows)
    point, idx, w = score(keys)
    by_stratum = defaultdict(list)
    for k in keys:
        by_stratum[valid[k]["stratum"]].append(k)
    rng = np.random.default_rng(0)
    boot = defaultdict(list)
    for _ in range(a.boot):
        pick = [tuple(by_stratum[s][j]) for s in by_stratum
                for j in rng.integers(0, len(by_stratum[s]), len(by_stratum[s]))]
        for n, v in score(pick)[0].items():
            boot[n].append(v)
    ci = {n: [float(v) for v in np.percentile(boot[n], [2.5, 97.5])] for n in boot}
    cm = np.zeros((len(CLASSES), len(CLASSES)))
    np.add.at(cm, (label[idx], pred[idx]), w)

    result = {"scores": point, "ci95": ci, "confusion_weighted": cm.round().astype(int).tolist(),
              "group_windows": int(group.sum()), "sample_person_clips": len(keys),
              "individual_windows_weighted": float(w[~group[idx]].sum())}
    json.dump(result, open(a.out, "w"), indent=1)
    print(f"GT grup üyesi pencere: {group.sum()}, örneklem kişi-klip: {len(keys)} "
          f"(tabaka: {dict(n_valid)}), ağırlıklı Individual pencere: {result['individual_windows_weighted']:.0f}")
    for n in CLASSES + ["mean_f1"]:
        print(f"{n:10s} {point[n]:.3f}  [{ci[n][0]:.3f}, {ci[n][1]:.3f}]")
    print("\nconfusion (ağırlıklı, satır GT, sütun tahmin):")
    print(f"{'':10s}" + "".join(f"{c[:5]:>8s}" for c in CLASSES))
    for n, row in zip(CLASSES, result["confusion_weighted"]):
        print(f"{n:10s}" + "".join(f"{v:8d}" for v in row))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
