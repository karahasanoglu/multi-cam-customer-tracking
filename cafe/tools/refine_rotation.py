"""Kamera dönmelerini aynı kişinin eklem noktalarıyla inceltir (3 serbestlikli dönme inceltmesi).

Aktarılan sekanslarda (cafe/tools/transfer_seq.py) kamera modeli yalnız dönme varsayımıyla taşınır; kayıt hatası ya da
kalibre edilen sekanstaki küçük hatalar kameralar arası üçgenlemeyi bozar (cafe/tools/calib_check.py kapısı). Burada kamera
merkezi, odak ve lens sabit kalır; her kameranın dönmesine küçük bir düzeltme (3 serbestlik) bulunur:

- Gözlemler: run_multicam'in evidence.pkl'inden, GT'siz seçilen aynı kişi çiftlerinin (cafe/multicam/pair_llr.py: güçlü 3B
  eşleşmeler ve geçişli eşleri) birlikte görüldüğü karelerde burun, omuzlar ve kalçalar (lens düzeltilmiş piksel).
- Amaç: her nokta iki kameradan üçgenlenir; iki kameradaki reprojeksiyon hatası Cauchy kaybıyla küçültülür
  (scipy.optimize.least_squares); düzeltmeler PRIOR_DEG ölçekli zayıf bir öncülle sıfıra çekilir.
- Doğrulama: düzeltme karelerin yarısıyla (çift kareler) öğrenilir, öbür yarıda kamera çifti başına medyan / p90 hata
  önce ve sonra yazılır. Ayrılmış karelerde kazanç yoksa dosya yazılmaz.

Çıktı: scenes/<mekân>/<seq>/cameras_rot.json (run_multicam --cameras ile denenir).

    python -m cafe.tools.refine_rotation outputs/multicam/D_s01_cam13_cam14_cam15_cam16
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from cafe import config
from cafe.multicam import tracklet_ids as ti
from cafe.multicam import world_tracking as wt
from cafe.multicam.camera_model import load_cameras
from cafe.multicam.geometry import reprojection_error, triangulate

PRIOR_DEG = 1.0        # düzeltme öncülünün ölçeği (derece)
SCALE_PX = 5.0         # Cauchy kaybının ölçeği (piksel)
MAX_POINTS = 6000      # öğrenmede en çok nokta (rastgele alt örnek)



def seq_of(run_dir):
    """Çıktı klasörü adından sekans (ör. E_s02_cam17_..._demo -> E_s02)."""
    m = re.match(r"([A-F]_[a-z]\d+)", Path(run_dir).name)
    if not m:
        sys.exit(f"sekans adı okunamadı: {run_dir}")
    return m.group(1)


def correspondences(run):
    """[(kamera a, kamera b, kare, nokta a, nokta b)] lens düzeltilmiş pikselde."""
    import pandas as pd
    run = Path(run)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(run / "tracks.csv")
    ev = ti.Evidence.load_run(run)
    obs, _, _ = ev.observations()
    if not len(obs):
        raise SystemExit(f"{run.name}: gözlem kaydı olmayan eski kanıt")
    points, _ = ev.same_person_keypoints(
        rows, meta.get("relabels", []), meta.get("scene_cuts", []),
        keypoints=wt.SETTINGS["keypoints"], conf_thr=wt.SETTINGS["keypoint_confidence"],
    )
    return points


def projections(cams, deltas):
    out = {}
    for c, m in cams.items():
        R = Rotation.from_rotvec(deltas[c]).as_matrix() @ m.R
        out[c] = m.K @ np.column_stack([R, -R @ m.C])
    return out


def residuals(points, P):
    res = np.empty((len(points), 2))
    for i, (ca, cb, _, pa, pb) in enumerate(points):
        X = triangulate(P[ca], pa, P[cb], pb)
        if X is None:
            res[i] = 50.0
            continue
        res[i] = reprojection_error(P[ca], X, pa), reprojection_error(P[cb], X, pb)
    return res


def report(points, P):
    per = defaultdict(list)
    for (ca, cb, *_), r in zip(points, residuals(points, P)):
        per[(min(ca, cb), max(ca, cb))].append(r.max())
    return {k: (float(np.median(v)), float(np.percentile(v, 90)), len(v)) for k, v in sorted(per.items())}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run", type=Path)
    p.add_argument("--write", action="store_true", help="ayrılmış karelerde kazanç olmasa da yaz")
    a = p.parse_args()
    seq = seq_of(a.run)
    path = config.seq_config(seq, "cameras")
    cams = load_cameras(path)
    points = correspondences(a.run)
    fit = [x for x in points if x[2] % 2 == 0]
    test = [x for x in points if x[2] % 2 == 1]
    if not fit or not test:
        raise SystemExit(f"{seq}: yeterli öğrenme ({len(fit)}) veya ayrılmış ({len(test)}) nokta yok")
    rng = np.random.default_rng(0)
    if len(fit) > MAX_POINTS:
        fit = [fit[i] for i in rng.choice(len(fit), MAX_POINTS, replace=False)]
    order = sorted(cams)
    prior = np.deg2rad(PRIOR_DEG)

    def fun(x):
        deltas = {c: x[3 * i:3 * i + 3] for i, c in enumerate(order)}
        r = residuals(fit, projections(cams, deltas)).ravel() / SCALE_PX
        return np.concatenate([r, x / prior * np.sqrt(len(fit)) / 20])

    sol = least_squares(fun, np.zeros(3 * len(order)), loss="cauchy", f_scale=1.0, x_scale=prior, max_nfev=200)
    deltas = {c: sol.x[3 * i:3 * i + 3] for i, c in enumerate(order)}
    before, after = report(test, projections(cams, {c: np.zeros(3) for c in order})), report(test, projections(cams, deltas))
    print(f"{seq}: öğrenme {len(fit)} nokta, ayrılmış {len(test)} nokta")
    print("düzeltme (derece):", {c: round(float(np.rad2deg(np.linalg.norm(d))), 3) for c, d in deltas.items()})
    print(f"{'çift':>7} {'önce medyan/p90':>17} {'sonra medyan/p90':>18}")
    gain = []
    for k in before:
        b, f = before[k], after[k]
        gain.append(b[0] - f[0])
        print(f"{k[0]}-{k[1]:>4} {b[0]:>8.1f} / {b[1]:<6.1f} {f[0]:>8.1f} / {f[1]:<6.1f}")
    if (not gain or np.mean(gain) <= 0) and not a.write:
        print("ayrılmış karelerde kazanç yok; yazılmadı")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    for c, d in deltas.items():
        data["cameras"][str(c)]["R"] = (Rotation.from_rotvec(d).as_matrix() @ cams[c].R).tolist()
    data["rotation_refinement"] = dict(source=str(a.run), degrees={str(c): float(np.rad2deg(np.linalg.norm(d)))
                                                                   for c, d in deltas.items()},
                                       held_out_before={f"{k[0]}-{k[1]}": v[:2] for k, v in before.items()},
                                       held_out_after={f"{k[0]}-{k[1]}": v[:2] for k, v in after.items()})
    out = path.with_name("cameras_rot.json")
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
