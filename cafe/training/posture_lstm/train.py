import argparse
import pickle
import random

import numpy as np
import torch
from torch import nn

from cafe.tracking.posture_model import LABELS, WINDOW, PostureLSTM, features, predict_tracks
from cafe import config

VAL_CAMS = {4, 12, 20, 24}  # A-D içinden en iyi epoch'u seçmek için ayrılan kameralar


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--windows-per-track", type=int, default=8)
    parser.add_argument("--switch-prob", type=float, default=0.3, help="iki track'i birleştirip etiket değiştirme olasılığı")
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--head", type=int, nargs="*", default=[16],
                        help="LSTM'den sonraki tam bağlı katmanlar, örn. --head 32 16 4 -> 64-32-16-4-2")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="lstm_32-16-2")
    return parser.parse_args()


def load(split):
    with open(config.POSTURE_LSTM_DATA / f"{split}.pkl", "rb") as f:
        tracks = pickle.load(f)
    for t in tracks:
        t["x"] = features(t["boxes"], t["kpts"], t["matched"])
        t["y"] = LABELS.index(t["label"])
    return tracks


def sample_window(tracks, by_label, rng, switch_prob):
    """Rastgele uzunlukta (1..WINDOW) pencere; switch_prob olasılıkla ortasında başka etiketli bir track'e geçer."""
    length = rng.randint(1, WINDOW)
    a = rng.choice(tracks)
    if length >= 2 and rng.random() < switch_prob:
        b = rng.choice(by_label[1 - a["y"]])
        cut = rng.randint(1, length - 1)
        parts = [(a, cut), (b, length - cut)]
    else:
        parts = [(a, length)]
    xs, ys = [], []
    for t, n in parts:
        n = min(n, len(t["x"]))
        s = rng.randint(0, len(t["x"]) - n)
        xs.append(t["x"][s:s + n])
        ys += [t["y"]] * n
    return np.concatenate(xs), np.array(ys)


def batches(items, size):
    for i in range(0, len(items), size):
        chunk = items[i:i + size]
        n = max(len(x) for x, _ in chunk)
        x = np.zeros((len(chunk), n, chunk[0][0].shape[1]), np.float32)
        y = np.full((len(chunk), n), -100, np.int64)
        for j, (xi, yi) in enumerate(chunk):
            x[j, :len(xi)], y[j, :len(yi)] = xi, yi
        yield torch.from_numpy(x), torch.from_numpy(y)


def evaluate(model, tracks, device):
    """Her karede o kareye kadar son WINDOW kareye bakan kararın doğruluğu."""
    model.eval()
    labels, _ = predict_tracks(model, [t["x"] for t in tracks], device)
    return np.mean([p == t["label"] for t, ps in zip(tracks, labels) for p in ps])


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tracks = load("train")
    train = [t for t in tracks if t["cam"] not in VAL_CAMS]
    val = [t for t in tracks if t["cam"] in VAL_CAMS]
    by_label = {k: [t for t in train if t["y"] == k] for k in range(len(LABELS))}
    print(f"Train track: {len(train)} ({len(by_label[0])} Sitting, {len(by_label[1])} Standing), val track: {len(val)}")

    config = {"hidden": args.hidden, "layers": args.layers, "head": args.head}
    model = PostureLSTM(**config).to(device)
    all_x = np.concatenate([t["x"] for t in train])
    model.mean.copy_(torch.from_numpy(all_x.mean(0)))
    model.std.copy_(torch.from_numpy(all_x.std(0) + 1e-6))
    counts = np.bincount(np.concatenate([np.full(len(t["x"]), t["y"]) for t in train]), minlength=len(LABELS))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / counts, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    out_dir = config.RUNS / "posture_lstm" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        items = [sample_window(train, by_label, rng, args.switch_prob)
                 for _ in range(len(train) * args.windows_per_track)]
        total = 0.0
        for x, y in batches(items, 256):
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        sched.step()
        acc = evaluate(model, val, device)
        mark = ""
        if acc > best:
            best = acc
            torch.save({"state": model.state_dict(), "config": config}, out_dir / "best.pt")
            mark = " *"
        print(f"epoch {epoch:2d}  loss {total / len(items):.4f}  val kare doğruluğu {acc:.3f}{mark}")
    print(f"En iyi val: {best:.3f}, ağırlık: {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
