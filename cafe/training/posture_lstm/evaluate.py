import argparse
import pickle
import random
from collections import defaultdict

import numpy as np
import torch

from cafe.tracking.posture_model import LABELS, WINDOW, features, load_model, predict_tracks, smooth
from cafe import config

N_SWITCH = 1000
LEG_KPTS = slice(11, 17)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["32-16-2=lstm_32-16-2"],
                        help="ad=run1,run2,... ; aynı modelin seed'leri virgülle ayrılır, sonuç ortalama ± std")
    parser.add_argument("--raw", action="store_true", help="histerezis uygulamadan ölç (varsayılan: pipeline gibi)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def track_groups(t):
    if t["labeled_frame"] is None:
        return ["Aktivite"]
    if t["source"] == "Individual":
        return ["Individual", "Individual zor" if not t["prelabel"] else "Individual ön etiketli",
                "Individual D" if t["cam"] >= 13 else "Individual B"]
    return ["Fighting/Selfie", "Fighting/Selfie zor" if not t["prelabel"] else "Fighting/Selfie ön etiketli"]


def frame_group(t, j):
    """Bacakların görünmediği kareler ayrıca ölçülür; kutu alt kenara değiyorsa bacak görüntü dışında."""
    if t["boxes"][j, 3] > 1070:
        return f"{t['label']} alt kenarda"
    if (t["kpts"][j, LEG_KPTS, 2] >= 0.3).sum() <= 1:
        return f"{t['label']} bacak görünmüyor"
    return None


def scores(tracks, preds):
    """preds: track başına kare etiketleri -> ({(tablo, grup): değer}, {(tablo, grup): örnek sayısı})."""
    acc = defaultdict(list)
    for t, p in zip(tracks, preds):
        groups = track_groups(t)
        if t["labeled_frame"] is not None:
            ok = p[t["frames"].index(t["labeled_frame"])] == t["label"]
            for g in groups:
                acc[("etiketli kare", g)].append(ok)
        for j, pj in enumerate(p):
            extra = frame_group(t, j)
            for g in groups + ["Tümü"] + ([extra] if extra else []):
                acc[("tüm kareler", g)].append(pj == t["label"])
        for g in groups + ["Tümü"]:
            acc[("değişim", g)] += [100 * (a != b) for a, b in zip(p, p[1:])]
    return {k: np.mean(v) for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}


def switch_pairs(tracks, rng):
    """Etiketi farklı iki track'in birleştirildiği sentetik ID switch örnekleri."""
    by_label = {l: [t for t in tracks if t["label"] == l] for l in LABELS}
    pairs = []
    for _ in range(N_SWITCH):
        a = rng.choice(tracks)
        b = rng.choice(by_label[LABELS[1 - LABELS.index(a["label"])]])
        na, nb = min(len(a["frames"]), WINDOW), min(len(b["frames"]), WINDOW)
        cat = lambda k: np.concatenate([a[k][-na:], b[k][:nb]])
        pairs.append({"x": features(cat("boxes"), cat("kpts"), cat("matched")), "target": b["label"], "start": na})
    return pairs


def lag(preds, target, start):
    """Geçişten sonra tahminin hedef etikete oturup bir daha değişmediği ilk kare."""
    after = preds[start:]
    return next((k for k in range(len(after)) if all(p == target for p in after[k:])), len(after))


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(config.POSTURE_LSTM_DATA / "eval.pkl", "rb") as f:
        tracks = pickle.load(f)
    xs = [features(t["boxes"], t["kpts"], t["matched"]) for t in tracks]
    pairs = switch_pairs(tracks, random.Random(args.seed))

    columns, lags, counts = {}, {}, None
    for spec in args.models:
        name, runs = spec.split("=")
        columns[name], lags[name] = [], []
        for run in runs.split(","):
            model = load_model(config.RUNS / "posture_lstm" / run / "best.pt", device)

            def predict(feats):
                labels, confs = predict_tracks(model, feats, device)
                return labels if args.raw else [smooth(l, c) for l, c in zip(labels, confs)]

            values, counts = scores(tracks, predict(xs))
            columns[name].append(values)
            preds = predict([p["x"] for p in pairs])
            lags[name].append(np.mean([lag(pr, p["target"], p["start"]) for pr, p in zip(preds, pairs)]))

    def cell(vals):
        return f"{np.mean(vals):.3f}" if len(vals) == 1 else f"{np.mean(vals):.3f}±{np.std(vals):.3f}"

    titles = {"etiketli kare": "Etiketlenen karede doğruluk (elle etiketlenen kırpmanın karesi)",
              "tüm kareler": "Tüm karelerde doğruluk (track etiketi tüm karelere yayılmış)",
              "değişim": "100 karede etiket değişimi (düşük = daha az titreme)"}
    order = ["Individual", "Individual ön etiketli", "Individual zor", "Individual D", "Individual B",
             "Fighting/Selfie", "Fighting/Selfie ön etiketli", "Fighting/Selfie zor", "Aktivite", "Tümü",
             "Sitting bacak görünmüyor", "Sitting alt kenarda", "Standing bacak görünmüyor", "Standing alt kenarda"]
    print(f"LSTM: {'histerezissiz' if args.raw else 'histerezisli (pipeline gibi)'}")
    for table, title in titles.items():
        print(f"\n{title}\n  {'grup':28s} {'n':>6s}" + "".join(f"{c:>22s}" for c in columns))
        for g in order:
            if (table, g) in counts:
                print(f"  {g:28s} {counts[(table, g)]:6d}"
                      + "".join(f"{cell([s[(table, g)] for s in col]):>22s}" for col in columns.values()))
    print(f"\nSentetik ID switch ({N_SWITCH} çift): yeni kişinin etiketine oturana kadar geçen ortalama kare (5 fps)")
    print("  " + "".join(f"{c:>22s}" for c in lags) + "\n  " + "".join(f"{cell(v):>22s}" for v in lags.values()))


if __name__ == "__main__":
    main()
