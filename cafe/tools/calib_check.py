"""Kalibrasyonun etiketsiz denetimi: aynı kişinin iki kameradaki eklem noktalarının reprojeksiyon hatası (piksel).

run_multicam'in çevrimdışı kipte yazdığı evidence.pkl'den, GT kullanmadan aynı kişi olduğu kesin çiftler seçilir
(cafe/multicam/pair_llr.py: güçlü 3B eşleşmeler ve onların geçişli eşleri). Bu çiftlerin birlikte görüldüğü her karede burun,
omuzlar ve kalçalar iki kameradan üçgenlenir; noktanın iki kameraya izdüşümünün tespit edilen noktaya uzaklığı (lens
düzeltilmiş piksel) kamera çifti başına toplanır. ARCHITECTURE_PLAN §1C kabul kapısı (1080p): medyan < 8 px ve
p90 < 18 px. Hata keypoint gürültüsünü de içerir, yani kalibrasyon hatasının üst sınırıdır.

    python -m cafe.tools.calib_check outputs/multicam/D_s01_cam13_cam14_cam15_cam16 ...
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from cafe.multicam import tracklet_ids as ti
from cafe.multicam import world_tracking as wt
from cafe.multicam.geometry import reprojection_error, triangulate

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


if __name__ == "__main__":
    main()
