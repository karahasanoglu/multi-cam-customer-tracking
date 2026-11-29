import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config

SEQS = [(s, c) for s in ("E_s01", "E_s02", "E_s03") for c in range(13, 17)] + \
       [(s, c) for s in ("F_s01", "F_s02", "F_s03") for c in range(5, 9)]
IOU_THR = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="tracks.csv çıktılarını cafe_rt GT'sine göre ölçer (IDF1, MOTA, IDSW)")
    parser.add_argument("--dir", default=str(config.OUT_DIR / "pose_tracking_lstm"), help="<seq>_camXX<suffix>/tracks.csv klasörlerinin yeri")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--gt", default="gt_fixed.txt", help="gt.txt: orijinal; gt_fixed.txt: klip sınırında bölünen kişiler birleştirilmiş")
    return parser.parse_args()


def read_boxes(path, frame_col, id_col, box):
    out = defaultdict(list)
    with open(path) as f:
        rows = csv.reader(f) if frame_col == 0 else csv.DictReader(f)
        for r in rows:
            out[int(r[frame_col])].append((int(r[id_col]), box(r)))
    return out


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def score(gt, pred):
    """CLEAR MOT eşleştirmesi (önceki eşleşme korunur) ve IDF1 için GT-tahmin ID eşleştirmesi.
    Dönüş: [GT kutu, tahmin kutu, TP, IDSW, IDTP]."""
    last, pairs = {}, defaultdict(int)
    n_gt = n_pred = tp = idsw = 0
    for f in sorted(set(gt) | set(pred)):
        g, p = gt.get(f, []), pred.get(f, [])
        n_gt += len(g)
        n_pred += len(p)
        if not (g and p):
            continue
        m = iou(np.array([b for _, b in g]), np.array([b for _, b in p]))
        cost = 1 - m - 10 * np.array([[last.get(gi) == pi for pi, _ in p] for gi, _ in g]) * (m >= IOU_THR)
        for r, c in zip(*linear_sum_assignment(cost)):
            if m[r, c] >= IOU_THR:
                gi, pi = g[r][0], p[c][0]
                tp += 1
                pairs[(gi, pi)] += 1
                idsw += gi in last and last[gi] != pi
                last[gi] = pi
    gids, pids = sorted({k[0] for k in pairs}), sorted({k[1] for k in pairs})
    w = np.zeros((len(gids), len(pids)))
    for (gi, pi), v in pairs.items():
        w[gids.index(gi), pids.index(pi)] = v
    idtp = w[linear_sum_assignment(-w)].sum() if w.size else 0
    return np.array([n_gt, n_pred, tp, idsw, idtp], float)


def metrics(s):
    n_gt, n_pred, tp, idsw, idtp = s
    return 2 * idtp / (n_gt + n_pred), 1 - (n_gt - tp + n_pred - tp + idsw) / n_gt, int(idsw)


def main():
    args = parse_args()
    out_dir = Path(args.dir)
    totals = {"dev (E)": np.zeros(5), "test (F)": np.zeros(5)}
    print(f"{'video':14s} {'IDF1':>6s} {'MOTA':>6s} {'IDSW':>5s}")
    for seq, cam in SEQS:
        path = out_dir / f"{seq}_cam{cam:02d}{args.suffix}" / "tracks.csv"
        if not path.exists():
            continue
        gt = read_boxes(config.DATA_DIR / seq / f"cam{cam:02d}" / "gt" / args.gt, 0, 1,
                        lambda r: [float(r[2]), float(r[3]), float(r[2]) + float(r[4]), float(r[3]) + float(r[5])])
        pred = read_boxes(path, "frame", "id", lambda r: [float(r[k]) for k in ("x1", "y1", "x2", "y2")])
        s = score(gt, pred)
        totals["dev (E)" if seq.startswith("E") else "test (F)"] += s
        print(f"{seq}_cam{cam:02d}    {'{:6.3f} {:6.3f} {:5d}'.format(*metrics(s))}")
    for name, s in totals.items():
        if s[0]:
            print(f"{name:14s} {'{:6.3f} {:6.3f} {:5d}'.format(*metrics(s))}")


if __name__ == "__main__":
    main()
