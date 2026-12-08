"""Alt kümedeki klipleri ardışık klip bloklarıyla train / val / test'e ayırır.

Bloklar en çok BLOCK kliptir; cafe_rt test sekansları test'e konur. Sınıf paylarının RATIOS'tan en az saptığı rastgele
atama seçilir. Farklı split'e düşen bitişik bloklar arasında bir klip gap olur.

    python action_recognition/prep/make_split.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
BLOCK = 10
FORCED_TEST = {"5-8": [range(23, 32), range(183, 192), range(526, 535)]}
CLASSES = ["Queueing", "Ordering", "Eating", "Working", "Fighting", "Selfie"]
TRIES = 5000


def blocks_of(place, clips):
    forced = {c for r in FORCED_TEST.get(place, []) for c in r}
    out = []
    run = [clips[0]]
    for c in clips[1:] + [None]:
        if c is not None and c == run[-1] + 1 and (c in forced) == (run[-1] in forced):
            run.append(c)
            continue
        n = int(np.ceil(len(run) / BLOCK))
        for part in np.array_split(run, n):
            out.append({"place": place, "clips": [int(x) for x in part], "forced": run[0] in forced})
        run = [c]
    return out


def apply_gaps(blocks, assign):
    out = {}
    for b, s in zip(blocks, assign):
        for c in b["clips"]:
            out[(b["place"], c)] = s
    for b, s in zip(blocks, assign):
        first = b["clips"][0]
        before = out.get((b["place"], first - 1))
        if before is not None and before != "gap" and before != s:
            out[(b["place"], first - 1 if b["forced"] else first)] = "gap"
    return out


def score(split, counts):
    total = {k: sum(v[k] for v in counts.values()) for k in CLASSES}
    worst = 0
    for s, r in RATIOS.items():
        for k in CLASSES:
            share = sum(counts[c][k] for c, sp in split.items() if sp == s) / max(total[k], 1)
            worst = max(worst, abs(share - r))
    return worst


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--subset", type=Path, default=ROOT / "splits" / "subset.csv")
    p.add_argument("--out", type=Path, default=ROOT / "splits" / "split.csv")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.subset, encoding="utf-8")))
    counts = {(r["place"], int(r["clip"])): {k: int(r[k]) for k in CLASSES} for r in rows}
    blocks = []
    for place in sorted({r["place"] for r in rows}):
        blocks += blocks_of(place, sorted(c for pl, c in counts if pl == place))

    rng = np.random.default_rng(a.seed)
    names = list(RATIOS)
    best, best_score = None, np.inf
    for _ in range(TRIES):
        assign = ["test" if b["forced"] else rng.choice(names, p=list(RATIOS.values())) for b in blocks]
        split = apply_gaps(blocks, assign)
        sc = score(split, counts)
        if sc < best_score:
            best, best_score = split, sc
    split = best

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["place", "clip", "block", "split"])
        for i, b in enumerate(blocks):
            for c in b["clips"]:
                w.writerow([b["place"], c, i, split[(b["place"], c)]])
    print(f"{len(blocks)} blok, en büyük pay sapması {best_score:.3f} -> {a.out}")
    for s in [*names, "gap"]:
        clips = [c for c, sp in split.items() if sp == s]
        print(f"  {s:5s} {len(clips):3d} klip  " + "  ".join(f"{k}:{sum(counts[c][k] for c in clips)}" for k in CLASSES))


if __name__ == "__main__":
    main()
