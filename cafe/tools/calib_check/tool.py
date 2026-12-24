"""Kalibrasyonun etiketsiz denetimi: aynı kişinin iki kameradaki eklem noktalarının reprojeksiyon hatası (piksel).

    python -m cafe.tools.calib_check outputs/multicam/E_s01_cam13_cam14_cam15_cam16 ...
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from cafe.core.multicam import tracklet_ids as ti
from cafe.core.multicam import world_tracking as wt
from cafe.core.multicam.geometry import reprojection_error, triangulate

GATE_MEDIAN, GATE_P90 = 8.0, 18.0
KEYPOINTS = wt.SETTINGS["keypoints"]


def pair_errors(run):
    """{(kamera a, kamera b): [piksel hatası]} kendiliğinden etiketli aynı kişi çiftlerinden."""
    run = Path(run)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(run / "tracks.csv")
    ev = ti.Evidence.load_run(run)
    obs, _, _ = ev.observations()
    if not len(obs) or not ev.P:
        raise SystemExit(f"{run.name}: gözlem kaydı olmayan eski kanıt; run_multicam ile yeniden üretin")
    points, n_same = ev.same_person_keypoints(
        rows, meta.get("relabels", []), meta.get("scene_cuts", []),
        keypoints=KEYPOINTS, conf_thr=wt.SETTINGS["keypoint_confidence"],
    )
    out = defaultdict(list)
    for ca, cb, _, pa, pb in points:
        Pa, Pb = ev.P[ca], ev.P[cb]
        X = triangulate(Pa, pa, Pb, pb)
        if X is None:
            continue
        out[(ca, cb)].append(max(reprojection_error(Pa, X, pa), reprojection_error(Pb, X, pb)))
    return out, n_same


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    print(f"{'kesit':>6} {'çift':>7} {'nokta':>6} {'medyan':>7} {'p90':>7}  kapı")
    for run in a.runs:
        errs, n = pair_errors(run)
        for (ca, cb), v in sorted(errs.items()):
            med, p90 = float(np.median(v)), float(np.percentile(v, 90))
            ok = med < GATE_MEDIAN and p90 < GATE_P90
            print(f"{run.name[:5]:>6} {ca}-{cb:>4} {len(v):>6} {med:>7.1f} {p90:>7.1f}  {'geçti' if ok else 'KALDI'}")
