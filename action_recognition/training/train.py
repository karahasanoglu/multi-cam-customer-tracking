"""GroupNet'i windows_*.npz üzerinde eğitir: kişi başına posture, grup başına aktivite.

Grup sınıfları Working, Eating, Fighting, Queueing (Queueing + Ordering) ve Other (Selfie + Individual). Grup, aynı kamera,
klip, GT grup ve orta karedeki üyelerin pencereleridir; her Individual tek kişilik gruptur. Eğitimde gruplar yarı
olasılıkla rastgele küçültülür (Fighting en az iki üye). Loss: posture CE (elle etiketli pencereler --manual-weight
ağırlıklı) + sınıf ağırlıklı grup CE. Val skoru (tam grup F1, tek kişi F1, posture F1 ortalaması) ile erken durur. Test tam
grupta ve tek kişilik gruplarda, ham ve son SMOOTH pencerenin ortalamasıyla raporlanır.

    python action_recognition/training/train.py            # -> runs/group_other_s0
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import GroupNet

ROOT = Path(__file__).resolve().parents[1]
POSTURE = ["Sitting", "Standing"]
CLASSES = ["Working", "Eating", "Fighting", "Queueing", "Other"]
# GT sınıfı -> grup sınıfı: 1 Queueing, 2 Ordering, 3 Eating, 4 Working, 5 Fighting, 6 Selfie, 7 Individual
CLS_INDEX = {4: 0, 3: 1, 5: 2, 1: 3, 2: 3, 6: 4, 7: 4}
INDIV_CLS = 7
FIGHT_CLS, FIGHT_IDX = 5, 2
SMOOTH = 10
N_BASE = 27


def load(split):
    return dict(np.load(ROOT / "data" / f"windows_{split}.npz"))


def n_feat(x):
    return (x.shape[2] + N_BASE) // 2


def valid_of(x):
    nf = n_feat(x)
    return np.concatenate([x[..., :N_BASE] != 0, x[..., nf:] > 0.5], -1)


def norm_stats(x):
    nf = n_feat(x)
    v = x[:, :, :nf].reshape(-1, nf)
    valid = valid_of(x).reshape(-1, nf)
    mean = np.array([v[valid[:, j], j].mean() if valid[:, j].any() else 0 for j in range(nf)], np.float32)
    std = np.array([v[valid[:, j], j].std() + 1e-6 if valid[:, j].any() else 1 for j in range(nf)], np.float32)
    return mean, std


def prep(d, mean, std, dev):
    x = d["x"].copy()
    nf = n_feat(x)
    x[:, :, :nf] = np.where(valid_of(x), (x[:, :, :nf] - mean) / std, 0)
    return torch.tensor(x, device=dev)


def f1(pred, true):
    tp = (pred & true).sum()
    p = tp / max(pred.sum(), 1)
    r = tp / max(true.sum(), 1)
    return float(2 * p * r / max(p + r, 1e-9)), float(p), float(r)


def groups_of(d, single=False):
    """Grup pencereleri: üyeler, sınıf, yumuşatma anahtarı ve orta kare. single: her pencere tek kişilik grup
    (Fighting hariç)."""
    meta, cls = d["meta"], d["cls"]
    keep = np.where((meta[:, 4] == 0) & np.isin(cls, list(CLS_INDEX)))[0]
    if single:
        keep = keep[cls[keep] != FIGHT_CLS]
        by = {(meta[i, 0], meta[i, 1], meta[i, 2], meta[i, 3]): [i] for i in keep}
    else:
        by = defaultdict(list)
        for i in keep:
            by[(meta[i, 0], meta[i, 1], -1 - meta[i, 2] if cls[i] == INDIV_CLS else meta[i, 5], meta[i, 3])].append(i)
    return {"members": list(by.values()), "labels": np.array([CLS_INDEX[cls[m[0]]] for m in by.values()]),
            "keys": [k[:3] for k in by], "frames": np.array([k[3] for k in by])}


def subsample(members, labels, chosen, rng):
    """Yarı olasılıkla tam grup, yoksa rastgele sayıda üye; Fighting en az iki üyeyle."""
    out = []
    for g in chosen:
        m = members[g]
        if len(m) > 1 and rng.random() < 0.5:
            k = rng.integers(2 if labels[g] == FIGHT_IDX else 1, len(m) + 1)
            m = list(rng.choice(m, k, replace=False))
        out.append(m)
    return out


def gather(members, dev):
    idx = torch.tensor(np.concatenate(members), device=dev)
    sizes = torch.tensor([len(m) for m in members], device=dev)
    return idx, sizes


@torch.no_grad()
def predict_groups(model, x, members):
    model.eval()
    out = []
    for s in range(0, len(members), 1024):
        idx, sizes = gather(members[s:s + 1024], x.device)
        out.append(model.group_logits(x[idx], sizes).softmax(1))
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def predict_posture(model, x):
    model.eval()
    return torch.cat([model.posture(model.embed(x[i:i + 4096])).softmax(1)
                      for i in range(0, len(x), 4096)]).cpu().numpy()


def smooth(prob, gs):
    """Aynı anahtarın son SMOOTH penceresinin ortalaması (yalnız geçmiş)."""
    out = prob.copy()
    by = defaultdict(list)
    for i, k in enumerate(gs["keys"]):
        by[k].append(i)
    for idx in by.values():
        idx = np.array(idx)[np.argsort(gs["frames"][idx])]
        c = np.cumsum(prob[idx], 0)
        prev = np.vstack([np.zeros((SMOOTH, prob.shape[1])), c])[:len(idx)]
        n = np.minimum(np.arange(1, len(idx) + 1), SMOOTH)[:, None]
        out[idx] = (c - prev) / n
    return out


def group_metrics(prob, gs):
    labels, pred = gs["labels"], prob.argmax(1)
    res = {}
    for i, n in enumerate(CLASSES):
        if (labels == i).any():
            f, pr, rc = f1(pred == i, labels == i)
            res[n] = {"f1": f, "precision": pr, "recall": rc, "n": int((labels == i).sum())}
    size = np.array([len(m) for m in gs["members"]])
    res["confusion"] = [[int(size[(labels == i) & (pred == j)].sum()) for j in range(len(CLASSES))]
                        for i in range(len(CLASSES))]
    res["mean_f1"] = float(np.mean([res[n]["f1"] for n in CLASSES if n in res]))
    return res


def posture_eval(d, post_p):
    """Elle posture etiketli pencerelerde posture F1."""
    res = {}
    m = d["posture_src"] == 1
    pred, true = post_p[m].argmax(1), d["posture"][m]
    res["posture"] = {c: {"f1": f1(pred == i, true == i)[0], "n": int((true == i).sum())} for i, c in enumerate(POSTURE)}
    present = [res["posture"][c]["f1"] for c in POSTURE if res["posture"][c]["n"]]
    res["posture_macro_f1"] = float(np.mean(present)) if present else 0.0
    res["posture_confusion"] = [[int(((true == i) & (pred == j)).sum()) for j in range(2)] for i in range(2)]
    return res


def evaluate(model, x, d, full, single):
    res = posture_eval(d, predict_posture(model, x))
    for name, gs in (("full", full), ("single", single)):
        prob = predict_groups(model, x, gs["members"])
        res[name] = group_metrics(prob, gs)
        res[name + "_smooth"] = group_metrics(smooth(prob, gs), gs)
    res["score"] = float(np.mean([res["full"]["mean_f1"], res["single"]["mean_f1"], res["posture_macro_f1"]]))
    return res


def print_matrix(title, rows, cols, m):
    print(f"  {title} (satır gerçek, sütun tahmin, satır %)")
    print("  " + " " * 10 + "".join(f"{c[:8]:>9s}" for c in cols) + "        n")
    for r, row in zip(rows, m):
        n = max(sum(row), 1)
        print(f"  {r[:10]:10s}" + "".join(f"{100 * v / n:9.1f}" for v in row) + f"{sum(row):9d}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="group_other")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--group-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--manual-weight", type=float, default=5.0, help="elle posture etiketlerinin kayıp ağırlığı")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / "runs" / f"{a.name}_s{a.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te = load("train"), load("val"), load("test")
    mean, std = norm_stats(tr["x"])
    xtr, xva, xte = (prep(d, mean, std, dev) for d in (tr, va, te))
    post_y = torch.tensor(tr["posture"], device=dev, dtype=torch.long)
    post_sw = torch.where(torch.tensor(tr["posture_src"], device=dev) == 1, a.manual_weight, 1.0)
    counts = np.bincount(tr["posture"][tr["posture"] >= 0], minlength=2)
    post_w = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), device=dev, dtype=torch.float32)

    gtr = groups_of(tr)
    mtr, ltr = gtr["members"], gtr["labels"]
    gva, sva = groups_of(va), groups_of(va, single=True)
    gte, ste = groups_of(te), groups_of(te, single=True)
    gcount = np.bincount(ltr, minlength=len(CLASSES))
    group_w = torch.tensor(gcount.sum() / (len(CLASSES) * gcount), device=dev, dtype=torch.float32)
    print(f"grup penceresi train {len(mtr)}, val {len(gva['members'])}, test {len(gte['members'])}; "
          f"train sınıf {gcount.tolist()}")

    model = GroupNet(xtr.shape[2], n_classes=len(CLASSES)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    print(f"train {len(xtr)}, val {len(xva)}, test {len(xte)} pencere, "
          f"{sum(q.numel() for q in model.parameters())} parametre")

    best, best_score, bad, log = None, -1, 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        start = time.time()
        perm = torch.randperm(len(xtr), device=dev)
        total = 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            post = model.posture(model.embed(xtr[idx]))
            y, ok = post_y[idx], post_y[idx] >= 0
            if ok.any():
                sw = post_w[y[ok]] * post_sw[idx][ok]
                loss = (F.cross_entropy(post[ok], y[ok], reduction="none") * sw).sum() / sw.sum()
            else:
                loss = post.sum() * 0
            chosen = rng.choice(len(mtr), a.group_batch, replace=False)
            gidx, sizes = gather(subsample(mtr, ltr, chosen, rng), dev)
            gy = torch.tensor(ltr[chosen], device=dev)
            loss = loss + F.cross_entropy(model.group_logits(xtr[gidx], sizes), gy, weight=group_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        res = evaluate(model, xva, va, gva, sva)
        log.append({"epoch": epoch, "loss": total / (len(perm) / a.batch), "val_score": res["score"]})
        per_class = " ".join("%s:%.2f" % (n[:5], res["full"][n]["f1"]) for n in CLASSES)
        print(f"epoch {epoch:2d} loss {log[-1]['loss']:.3f} val skor {res['score']:.3f} "
              f"({per_class} post:{res['posture_macro_f1']:.2f}) {time.time() - start:.0f} sn")
        if res["score"] > best_score:
            best_score, bad = res["score"], 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break

    model.load_state_dict(best)
    result = {"args": vars(a), "log": log, "val": evaluate(model, xva, va, gva, sva),
              "test": evaluate(model, xte, te, gte, ste)}
    torch.save({"model": best, "mean": mean, "std": std, "n_in": xtr.shape[2], "classes": CLASSES},
               out_dir / "best.pt")
    json.dump(result, open(out_dir / "metrics.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    r = result["test"]
    print("TEST F1 (tam grup | tam grup yumuşak | tek kişi | tek kişi yumuşak):")
    for n in CLASSES:
        vals = [r[k][n]["f1"] if n in r[k] else float("nan") for k in ("full", "full_smooth", "single", "single_smooth")]
        print(f"  {n:9s} " + "  ".join(f"{v:.3f}" for v in vals))
    print(f"  posture macro-F1 {r['posture_macro_f1']:.3f}")
    print_matrix("aktivite, tam grup yumuşak (kişi sayısı)", CLASSES, CLASSES, r["full_smooth"]["confusion"])
    print_matrix("aktivite, tek kişi yumuşak", CLASSES, CLASSES, r["single_smooth"]["confusion"])
    print_matrix("posture", POSTURE, POSTURE, r["posture_confusion"])
    print(f"  skor {r['score']:.3f} -> {out_dir}")


if __name__ == "__main__":
    main()
