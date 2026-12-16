"""Global kimlik değişimlerinin (kamera başına GT'ye göre IDSW) nedenleri.

Her GT kişisi, her karede IoU >= 0,5 ile bir kutuya eşlenir (önceki eşleşme korunur, eval_mot ile aynı kural). Kişinin
global kimliği değiştiğinde neden şöyle sınıflanır:
- yerel iz geçişi: yeni kutunun yerel izi daha önce başka bir GT kişisini taşıyordu (yerel izleyici kişi değiştirdi ve
  global kimliği yanında getirdi);
- sıra: o yerel izde o karelerde sıra düzeltmesi var;
- kopma (sıçrama / geometri / kalkış): o yerel izde bağ koparılmış;
- yeni yerel iz: kişinin yerel izi değişti (yeni iz başka bir kimlikle başladı);
- diğer.

    python -m cafe.tools.diag_idsw outputs/multicam/D_s01_cam13_cam14_cam15_cam16
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from cafe import config
from cafe.tools.eval_mot import IOU_THR, iou, read_boxes


def events(run, t=None):
    """t: global_id sütunlu tracks.csv tablosu (varsayılan: run/tracks.csv; cafe/tools/replay_ids.py yeniden hesaplanmış
    kimliklerle verir)."""
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    seq = meta["sequence"]
    t = pd.read_csv(run / "tracks.csv").dropna(subset=["global_id"]) if t is None else t   # boş: kimliksiz kutu
    breaks = defaultdict(list)
    for b in meta.get("link_breaks", []):
        breaks[(b["camera"], b["local_id"])].append((b["frame"], b["reason"]))
    out = []
    for cam, rows in t.groupby("camera"):
        gt = read_boxes(config.DATA_DIR / seq / f"cam{cam:02d}" / "gt" / "gt_fixed.txt", 0, 1,
                        lambda r: [float(r[2]), float(r[3]), float(r[2]) + float(r[4]), float(r[3]) + float(r[5])])
        by_frame = {int(f): g for f, g in rows.groupby("frame")}
        last, carried = {}, {}          # gt id -> (local, global); local id -> last gt id it showed
        for f in sorted(gt):
            g = gt[f]
            p = by_frame.get(f)
            if p is None or not g:
                continue
            boxes = p[["x1", "y1", "x2", "y2"]].to_numpy()
            m = iou(np.array([b for _, b in g]), boxes)
            prev = [[last.get(gi, (None, None))[1] == p.global_id.iloc[k] for k in range(len(p))] for gi, _ in g]
            cost = 1 - m - 10 * np.array(prev) * (m >= IOU_THR)
            for r, k in zip(*linear_sum_assignment(cost)):
                if m[r, k] < IOU_THR:
                    continue
                gi = g[r][0]
                local, gid = int(p.local_id.iloc[k]), int(p.global_id.iloc[k])
                if gi in last and last[gi][1] != gid:
                    old_local = last[gi][0]
                    near = [reason for fr, reason in breaks[(cam, local)] + breaks[(cam, old_local)] if f - 3 <= fr <= f + 1]
                    if carried.get(local, gi) != gi:
                        cause = "yerel iz geçişi"
                    elif "sıra" in near:
                        cause = "sıra"
                    elif near:
                        cause = "kopma: " + near[0]
                    elif local != old_local:
                        cause = "yeni yerel iz"
                    else:
                        cause = "diğer"
                    out.append(dict(seq=seq, cam=int(cam), frame=f, gt=gi, old=last[gi], new=(local, gid), cause=cause))
                last[gi] = (local, gid)
                carried[local] = gi
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    total = Counter()
    for run in a.runs:
        ev = events(run)
        c = Counter(e["cause"] for e in ev)
        total += c
        print(f"{run.name}: {len(ev)}  " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
        if a.list:
            for e in ev:
                print("   ", e)
    print("toplam:", sum(total.values()), dict(total.most_common()))


if __name__ == "__main__":
    main()
