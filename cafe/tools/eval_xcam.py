"""Kameralar arası (global) kimlik değerlendirmesi: aynı kişi bütün kameralarda tek global kimlik alıyor mu?

    python -m cafe.tools.eval_xcam outputs/multicam/D_s01_cam13_cam14_cam15_cam16 ... [--verbose]

Her çıktı klasöründe tracks.csv bulunur; sekans klasör adının başındaki E_xNN'dir. Doğruluk verisi: kamera başına kutular
data/cafe_rt/sequences/<seq>/camNN/gt/gt_fixed.txt, kameralar arası kişi eşlemesi
data/cafe_rt/sequences/<seq>/xcam_gt.json:
  {"people": {"P1": {"13": [gt id], ...}, ...},
   "split":  {"15": {"5": [[ilk, son, "P2"], [ilk, son, "P7" ya da null]]}},   # GT izinin içinde kimlik değişimi
   "ignore": {"16": [gt id]}}                                                 # kişisi belirlenemeyen GT izleri
GT izleri 3B uyumla kümelendi ve kırpıntılardan gözle doğrulandı.

Ölçütler:
  IDF1   kameralar arası kimlik F1'i (Ristani vd. 2016): tüm kameralar ve kareler birlikte; GT ve tahmin kutuları her
         (kamera, kare) için Macar yöntemiyle IoU >= 0,5 eşlenir; kişiler ile global kimlikler arasında bütün sekans
         için tek bir en iyi bire bir eşleme yapılır; IDF1 = 2 IDTP / (GT kutusu + tahmin kutusu).
  frag   kişi başına en az N eşlenmiş kutusu olan farklı global kimlik sayısı (ortalama) ve toplam fazla kimlik.
  mix    iki ya da daha çok kişiyi karıştıran global kimlik sayısı.
Kişisi belirsiz GT kutuları eşleşmeye katılır ama sayımlardan (onlara eşlenen tahminlerle birlikte) çıkarılır.
"""
import argparse, csv, json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
from cafe.multicam.geometry import iou_matrix

CAMS = (13, 14, 15, 16)


def load_gt(root, gt_dir, seq):
    path = (Path(root) / f"data/cafe_rt/sequences/{seq}/xcam_gt.json" if gt_dir is None
            else Path(gt_dir) / f"{seq}_xcam.json")
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    person = {}
    for p, d in spec["people"].items():
        for c, ids in d.items():
            for i in ids:
                assert (int(c), i) not in person, f"{seq}: GT track {c}:{i} has two persons"
                person[(int(c), i)] = p
    ignore = {(int(c), i) for c, ids in spec.get("ignore", {}).items() for i in ids}
    split = {(int(c), int(i)): segs for c, d in spec.get("split", {}).items() for i, segs in d.items()}
    for k in split:
        assert k not in person and k not in ignore, f"{seq}: GT track {k} is both split and listed elsewhere"
    boxes = defaultdict(list)                      # (cam, frame) -> [(person or None, box)]
    for c in CAMS:
        f = Path(root) / f"data/cafe_rt/sequences/{seq}/cam{c}/gt/gt_fixed.txt"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for r in csv.reader(fh):
                fr, i, x, y, w, h = int(r[0]), int(r[1]), *map(float, r[2:6])
                if (c, i) in ignore:
                    p = None
                elif (c, i) in person:
                    p = person[(c, i)]
                elif (c, i) in split:
                    seg = [s for s in split[(c, i)] if s[0] <= fr <= s[1]]
                    if len(seg) != 1:
                        sys.exit(f"{seq}: split GT track cam{c} id {i} has no single segment for frame {fr}")
                    p = seg[0][2]
                else:
                    sys.exit(f"{seq}: GT track cam{c} id {i} is neither in people, split nor ignore")
                boxes[(c, fr)].append((p, [x, y, x + w, y + h]))
    dup = sum(len(v) - len({p for p, _ in v if p}) - sum(p is None for p, _ in v) for v in boxes.values())
    if dup:
        print(f"warning: {seq}: {dup} (camera, frame) cases where one person has two GT boxes", file=sys.stderr)
    return boxes, spec["people"]


def load_pred(run_dir):
    boxes = defaultdict(list)                      # (cam, frame) -> [(gid, box)]
    with open(Path(run_dir) / "tracks.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["global_id"] == "":
                continue
            boxes[(int(r["camera"]), int(r["frame"]))].append(
                (int(float(r["global_id"])), [float(r[k]) for k in ("x1", "y1", "x2", "y2")]))
    return boxes


def evaluate(gt, pred, min_boxes=10):
    n_gt = n_pred = 0
    co = defaultdict(int)                          # (person, gid) -> matched boxes
    for key in set(gt) | set(pred):
        G, P = gt.get(key, []), pred.get(key, [])
        ignored_pred = set()
        if G and P:
            M = iou_matrix([b for _, b in G], [b for _, b in P])
            for a, b in zip(*linear_sum_assignment(-M)):
                if M[a, b] >= .5:
                    if G[a][0] is None:
                        ignored_pred.add(b)
                    else:
                        co[(G[a][0], P[b][0])] += 1
        n_gt += sum(p is not None for p, _ in G)
        n_pred += len(P) - len(ignored_pred)
    persons = sorted({p for p, _ in co}); gids = sorted({g for _, g in co})
    idtp = 0; assign = {}
    if co:
        C = np.zeros((len(persons), len(gids)))
        pi = {p: i for i, p in enumerate(persons)}; gi = {g: j for j, g in enumerate(gids)}
        for (p, g), n in co.items():
            C[pi[p], gi[g]] = n
        for a, b in zip(*linear_sum_assignment(-C)):
            if C[a, b] > 0:
                idtp += int(C[a, b]); assign[persons[a]] = gids[b]
    frag = defaultdict(set); mix = defaultdict(set)
    for (p, g), n in co.items():
        if n >= min_boxes:
            frag[p].add(g); mix[g].add(p)
    matched = sum(co.values())
    return dict(n_gt=n_gt, n_pred=n_pred, matched=matched, idtp=idtp,
                idf1=2 * idtp / max(n_gt + n_pred, 1), idp=idtp / max(n_pred, 1), idr=idtp / max(n_gt, 1),
                frag={p: sorted(v) for p, v in frag.items()}, mix={g: sorted(v) for g, v in mix.items() if len(v) >= 2},
                co=dict(co), assign=assign)


def seq_of(run_dir):
    m = re.match(r"([A-F]_[a-z]\d+)", Path(run_dir).name)
    if not m:
        sys.exit(f"cannot read the sequence from {run_dir}")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--gt-dir", default=None, help="<seq>_xcam.json klasörü (varsayılan: veri klasörü)")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--min-boxes", type=int, default=10)
    a = ap.parse_args()
    head = f"{'run':<46} {'pers':>4} {'GT':>6} {'pred':>6} {'det%':>6} {'IDP':>6} {'IDR':>6} {'IDF1':>6} " \
           f"{'frag':>5} {'extra':>5} {'gids':>5} {'mixed':>5}"
    print(head); print("-" * len(head))
    tot = defaultdict(int); fr_all = []
    for run in a.runs:
        seq = seq_of(run)
        gt, people = load_gt(a.root, a.gt_dir, seq)
        r = evaluate(gt, load_pred(run), a.min_boxes)
        fr = [len(r["frag"].get(p, [])) for p in people]
        fr_cov = [n for n in fr if n > 0]
        extra = sum(max(0, n - 1) for n in fr)
        n_gids = len({g for (p, g), n in r["co"].items() if n >= a.min_boxes})
        print(f"{Path(run).name[:46]:<46} {len(people):>4} {r['n_gt']:>6} {r['n_pred']:>6} "
              f"{100 * r['matched'] / max(r['n_gt'], 1):>6.1f} {100 * r['idp']:>6.1f} {100 * r['idr']:>6.1f} "
              f"{100 * r['idf1']:>6.1f} {np.mean(fr_cov) if fr_cov else 0:>5.2f} {extra:>5} {n_gids:>5} {len(r['mix']):>5}")
        for k in ("n_gt", "n_pred", "matched", "idtp"):
            tot[k] += r[k]
        tot["extra"] += extra; tot["gids"] += n_gids; tot["mixed"] += len(r["mix"]); tot["people"] += len(people)
        fr_all += fr_cov
        if a.verbose:
            for g, ps in sorted(r["mix"].items()):
                parts = ", ".join(f"{p}:{r['co'][(p, g)]}" for p in sorted(ps, key=lambda p: -r["co"][(p, g)]))
                print(f"    mixed gid {g}: {parts}")
            for p in people:
                gs = r["frag"].get(p, [])
                if len(gs) > 1:
                    parts = ", ".join(f"{g}:{r['co'][(p, g)]}" for g in sorted(gs, key=lambda g: -r["co"][(p, g)]))
                    print(f"    fragmented {p} (assigned gid {r['assign'].get(p)}): {parts}")
    if len(a.runs) > 1:
        print("-" * len(head))
        idf1 = 2 * tot["idtp"] / max(tot["n_gt"] + tot["n_pred"], 1)
        print(f"{'TOTAL':<46} {tot['people']:>4} {tot['n_gt']:>6} {tot['n_pred']:>6} "
              f"{100 * tot['matched'] / max(tot['n_gt'], 1):>6.1f} {100 * tot['idtp'] / max(tot['n_pred'], 1):>6.1f} "
              f"{100 * tot['idtp'] / max(tot['n_gt'], 1):>6.1f} {100 * idf1:>6.1f} "
              f"{np.mean(fr_all) if fr_all else 0:>5.2f} {tot['extra']:>5} {tot['gids']:>5} {tot['mixed']:>5}")
    print("\ndet%% = matched GT boxes (IoU>=0.5); frag = mean #global_ids per covered person (>= %d boxes); extra = "
          "sum(frag-1); gids = global_ids with >= %d boxes on some person; mixed = global_ids with >= 2 persons."
          % (a.min_boxes, a.min_boxes))


if __name__ == "__main__":
    main()
