"""Yaklaşık kroki (configs/<seq>_plan.json) üretir.

- Ölçek: referans kamerada (cam15) orta masanın üst yüzey köşeleri, kabul edilen masa ölçüsünde (varsayılan 1,4 x 0,8 m)
  bir dikdörtgene eşlenir. Masa üstü zeminden ~0,75 m yüksekte olduğu için ölçek yaklaşıktır; kroki yalnız kaba konum
  kuralı (yaklaşık 1,5 m) içindir.
- Diğer kameralar: görsel olarak doğrulanmış ortak kimlik kümelerindeki kişilerin aynı karedeki ayak noktaları (kutu alt
  orta noktası, kutu alt kenara değmiyor) lens düzeltmesinden sonra referans kameraya RANSAC homografisiyle bağlanır ve
  krokiye taşınır. Inlier çiftlerinden ızgaraya yayılmış uyum ve kontrol noktaları dosyaya yazılır."""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from floor_plan import load_plan
from lens import undistort_points
from run_global_ids import resolve


def spread(points, n, cells=(6, 4), skip=()):
    """Görüntüye yayılmış en fazla n indeks (hücre başına bir tane)."""
    xs, ys = points[:, 0], points[:, 1]
    gx = np.clip(((xs - xs.min()) / (np.ptp(xs) + 1e-9) * cells[0]).astype(int), 0, cells[0] - 1)
    gy = np.clip(((ys - ys.min()) / (np.ptp(ys) + 1e-9) * cells[1]).astype(int), 0, cells[1] - 1)
    picked, used = [], set()
    for i in np.random.default_rng(0).permutation(len(points)):
        if i in skip or (gx[i], gy[i]) in used:
            continue
        used.add((gx[i], gy[i])); picked.append(int(i))
        if len(picked) == n:
            break
    return picked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--reference", type=int, default=15)
    p.add_argument("--table", type=float, nargs=8, required=True,
                   help="referans kamerada masa üst köşeleri (ham piksel) L uzak R yakın sırasıyla: x y x y x y x y")
    p.add_argument("--table-size", type=float, nargs=2, default=[1.4, 0.8])
    p.add_argument("--trusted", type=int, nargs="+", required=True, help="görsel olarak doğrulanmış global ID'ler")
    p.add_argument("--clusters", type=Path, default=config.OUT_DIR / "global_ids" / "E_s01" / "clusters.csv")
    p.add_argument("--k", type=float, default=-0.26)
    a = p.parse_args()
    size = (1920, 1080)
    und = lambda pts: undistort_points(np.float64(pts).reshape(-1, 2), a.k, size)
    corners = und(np.float64(a.table).reshape(4, 2))
    w, h = a.table_size
    if np.linalg.norm(corners[0] - corners[1]) < np.linalg.norm(corners[1] - corners[2]):
        w, h = h, w
    plan_corners = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
    Hr = cv2.getPerspectiveTransform(np.float32(corners), np.float32(plan_corners)).astype(float)
    cameras = {str(a.reference): {"k": a.k, "image_size": list(size), "reference": True,
                                   "fit": [[c.tolist(), q.tolist()] for c, q in zip(corners, plan_corners)]}}

    cache = config.OUT_DIR / "global_ids" / f"{a.seq}_{'_'.join(map(str, a.cams))}_cache.pkl"
    frames_log, _, alias, _, sizes = pickle.load(open(cache, "rb"))
    clusters = {int(r["global_id"]): [tuple(map(int, m[3:].split(":"))) for m in r["members"].split()]
                for r in csv.DictReader(open(a.clusters))}
    boxes = {}
    for idx, log in enumerate(frames_log, 1):
        for c, entries in log.items():
            for lid, b in entries:
                boxes.setdefault(resolve(alias, (c, lid)), {})[idx] = b
    foot = lambda b: [(b[0] + b[2]) / 2, b[3]]
    report = {}
    for cam in a.cams:
        if cam == a.reference:
            continue
        src, ref = [], []
        for g in a.trusted:
            for x in [m for m in clusters.get(g, []) if m[0] == cam]:
                for y in [m for m in clusters[g] if m[0] == a.reference]:
                    for f in boxes.get(x, {}).keys() & boxes.get(y, {}).keys():
                        bx, by = boxes[x][f], boxes[y][f]
                        if bx[3] < size[1] - 5 and by[3] < size[1] - 5:
                            src.append(foot(bx)); ref.append(foot(by))
        if len(src) < 12:
            report[cam] = f"atlandı: {len(src)} çift"
            continue
        src_u, ref_u = und(src), und(ref)
        H, mask = cv2.findHomography(np.float32(src_u), np.float32(ref_u), cv2.RANSAC, 25.0)
        inl = np.flatnonzero(mask.ravel())
        plan = cv2.perspectiveTransform(np.float32(ref_u[inl])[None], Hr)[0]
        fit = spread(plan, 20)
        check = spread(plan, 6, skip=set(fit))
        cameras[str(cam)] = {"k": a.k, "image_size": list(size), "source": "people",
                             "fit": [[src_u[inl[i]].tolist(), plan[i].tolist()] for i in fit],
                             "check": [[src_u[inl[i]].tolist(), plan[i].tolist()] for i in check]}
        report[cam] = f"{len(src)} çift, {len(inl)} inlier, uyum {len(fit)}, kontrol {len(check)}"
    out = ROOT / "configs" / f"{a.seq}_plan.json"
    out.write_text(json.dumps({"sequence": a.seq, "approximate": True, "units": "m", "reference": a.reference,
                               "table_size_m": a.table_size, "trusted_clusters": a.trusted, "cameras": cameras},
                              indent=1), encoding="utf-8")
    for cam, text in report.items():
        print(f"cam{cam}: {text}")
    planned = load_plan(out, {int(c): list(size) for c in cameras})
    for cam, pc in planned.items():
        data = cameras[str(cam)]
        for label in ("fit", "check"):
            pts = np.float64(data.get(label, []))
            if len(pts):
                err = np.linalg.norm(cv2.perspectiveTransform(pts[None, :, 0], pc.H)[0] - pts[:, 1], axis=1)
                print(f"cam{cam} {label}: ortanca {np.median(err):.2f} m, en büyük {err.max():.2f} m")
    print(out)


if __name__ == "__main__":
    main()
