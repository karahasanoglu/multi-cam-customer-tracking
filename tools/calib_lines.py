"""Ortak lens katsayısı k, odak f ve kamera dönmesi için kaçış noktası taraması (dört kamera kalibrasyonu, adım 1–2).

Çizgi parçaları (LSD) arka plan görüntüsünün k0 ile düzeltilmiş halinde bulunur, uçları ham piksele geri taşınır. Her
aday k için uçlar yeniden düzeltilir, RANSAC ile kaçış noktaları bulunur ve dik üçlüden (dikey + iki yatay) odak
hesaplanır: dik iki kaçış noktası için f^2 = -(v1 - c)·(v2 - c). Doğru k'da dört kameranın f'i birbirine ve kendi üç
çiftine yakın olmalıdır. Seçilen k'da kamera başına dönme başlangıcı (R) yazılır; X/Y eksen sırası ve işareti
bundle_calib.py'de landmark'larla çözülür.

Çıktı: configs/<mekân>/<seq>/lens_vp.json ve outputs/calibration/vp_camXX.jpg."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from camera_model import rotation_from_directions
from lens import distort_points, undistort_image, undistort_points

OUT = config.OUT_DIR / "calibration"


def segments(image, k0, min_len=45):
    """Ham pikselde parça uçları (N, 2, 2); düzeltilmiş görüntünün siyah kenarına değenler atılır."""
    size = image.shape[1::-1]
    und = undistort_image(image, k0)
    valid = cv2.erode((und.sum(2) > 12).astype(np.uint8), np.ones((31, 31), np.uint8))
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY))[0]
    lines = lines.reshape(-1, 4)
    keep = [s for s in lines if np.hypot(s[2] - s[0], s[3] - s[1]) >= min_len
            and valid[int(s[1]), int(s[0])] and valid[int(s[3]), int(s[2])]]
    ends = np.float64(keep).reshape(-1, 2, 2)
    return distort_points(ends.reshape(-1, 2), k0, size).reshape(-1, 2, 2)


def _inliers(segs, vp, thr_deg):
    mid = segs.mean(1)
    d = segs[:, 1] - segs[:, 0]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = np.tile(vp[:2], (len(segs), 1)) if abs(vp[2]) < 1e-9 else vp[:2] / vp[2] - mid
    t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
    return np.abs((d * t).sum(1)) > np.cos(np.radians(thr_deg))


def vanishing_points(segs, rng, n_vp=5, iters=2500, thr_deg=1.2):
    """Ardışık RANSAC: her tur en çok parça uzunluğunu destekleyen kaçış noktası. Dönüş: [(vp, inlier indeksleri)]."""
    length = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
    hom = np.concatenate([segs, np.ones((len(segs), 2, 1))], 2)
    lines = np.cross(hom[:, 0], hom[:, 1])
    remaining, out = np.arange(len(segs)), []
    for _ in range(n_vp):
        if len(remaining) < 8:
            break
        best, score = None, 0
        for _ in range(iters):
            i, j = rng.choice(remaining, 2, replace=False)
            vp = np.cross(lines[i], lines[j])
            if np.linalg.norm(vp) < 1e-9:
                continue
            vp /= np.linalg.norm(vp)
            m = _inliers(segs[remaining], vp, thr_deg)
            if length[remaining][m].sum() > score:
                best, score = (vp, remaining[m]), length[remaining][m].sum()
        if best is None:
            break
        idx = best[1]
        L = lines[idx] / np.linalg.norm(lines[idx][:, :2], axis=1, keepdims=True) * length[idx][:, None]
        vp = np.linalg.svd(L)[2][-1]
        out.append((vp, idx))
        remaining = np.setdiff1d(remaining, idx)
    return out


def focal(v1, v2, centre):
    if abs(v1[2]) < 1e-9 or abs(v2[2]) < 1e-9:
        return np.nan
    val = -((v1[:2] / v1[2] - centre) @ (v2[:2] / v2[2] - centre))
    return float(np.sqrt(val)) if val > 0 else np.nan


def triplet(vps, segs, centre):
    """Dikey kaçış noktası: kameralar aşağı baktığı için görüntünün altında; oradaki en güçlü küme (yoksa parçaları
    en dik olan). Yataylar: üç f değeri en tutarlı olan çift."""
    below = [i for i, (v, _) in enumerate(vps) if abs(v[2]) > 1e-9 and v[1] / v[2] > 2 * centre[1]]
    steep = [np.mean(np.abs(segs[idx, 1, 1] - segs[idx, 0, 1]) / np.linalg.norm(segs[idx, 1] - segs[idx, 0], axis=1))
             for _, idx in vps]
    z = below[0] if below else int(np.argmax(steep))
    rest = [i for i in range(len(vps)) if i != z]
    best, best_fs = None, [np.nan] * 3
    for a in range(len(rest)):
        for b in range(a + 1, len(rest)):
            h1, h2 = rest[a], rest[b]
            fs = [focal(vps[z][0], vps[h1][0], centre), focal(vps[z][0], vps[h2][0], centre),
                  focal(vps[h1][0], vps[h2][0], centre)]
            if not np.isnan(fs).any() and (best is None or np.std(fs) / np.mean(fs) < np.std(best_fs) / np.mean(best_fs)):
                best, best_fs = (z, h1, h2), fs
    return best, best_fs


def directions(vps, f, centre):
    """Kaçış noktalarından kamera çerçevesinde eksen yönleri; dikey eksen görüntüde yukarıyı (y < 0) gösterecek."""
    Kinv = np.linalg.inv(np.array([[f, 0, centre[0]], [0, f, centre[1]], [0, 0, 1.0]]))
    d = [Kinv @ (v / np.linalg.norm(v)) for v in vps]
    d = [x / np.linalg.norm(x) for x in d]
    if d[2][1] > 0:
        d[2] = -d[2]
    d[1] = np.cross(d[2], d[0])  # sağ el: Y = Z x X
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--k0", type=float, default=-0.34, help="parça tespiti için düzeltme katsayısı")
    p.add_argument("--ks", type=float, nargs="+", default=[round(x, 2) for x in np.arange(-.50, -.149, .04)])
    a = p.parse_args()
    rng = np.random.default_rng(7)
    images = {c: cv2.imread(str(OUT / f"{a.seq}_cam{c:02d}_bg.png")) for c in a.cams}
    missing = [c for c, im in images.items() if im is None]
    if missing:
        raise SystemExit(f"Arka plan yok: {missing}. Önce: python tools/calib_assist.py background --seq {a.seq} --cams ...")
    size = images[a.cams[0]].shape[1::-1]
    centre = np.asarray(size, float) / 2
    segs = {c: segments(im, a.k0) for c, im in images.items()}
    sweep = []
    for k in a.ks:
        row = {"k": k, "f": {}, "internal": {}, "triplet": {}}
        for c in a.cams:
            und = undistort_points(segs[c].reshape(-1, 2), k, size).reshape(-1, 2, 2)
            vps = vanishing_points(und, rng)
            idx, fs = triplet(vps, und, centre)
            row["f"][c] = float(np.mean(fs))
            row["internal"][c] = float(np.std(fs) / np.mean(fs))
            row["triplet"][c] = None if idx is None else [vps[i][0].tolist() for i in idx]
        f = np.array(list(row["f"].values()))
        row["across"] = float(np.nanstd(f) / np.nanmean(f))
        row["internal_mean"] = float(np.nanmean(list(row["internal"].values())))
        sweep.append(row)
        print(f"k={k:+.2f}  " + "  ".join(f"cam{c}: f={row['f'][c]:5.0f} ({100 * row['internal'][c]:4.1f}%)" for c in a.cams)
              + f"  | kameralar arası {100 * row['across']:4.1f}%  ortalama iç {100 * row['internal_mean']:4.1f}%")
    score = [r["across"] + r["internal_mean"] if np.isfinite(list(r["f"].values())).all() else np.inf for r in sweep]
    best = sweep[int(np.argmin(score))]
    f = float(np.nanmedian(list(best["f"].values())))
    cameras, angles = {}, {}
    for c in a.cams:
        if best["triplet"][c] is None:
            continue
        z, h1, h2 = (np.asarray(v) for v in best["triplet"][c])
        Kinv = np.linalg.inv(np.array([[f, 0, centre[0]], [0, f, centre[1]], [0, 0, 1]]))
        raw = [Kinv @ v / np.linalg.norm(Kinv @ v) for v in (h1, h2, z)]
        dev = max(abs(90 - np.degrees(np.arccos(abs(raw[i] @ raw[j])))) for i, j in ((0, 1), (0, 2), (1, 2)))
        d = directions([h1, h2, z], f, centre)
        angles[c] = float(dev)
        R = rotation_from_directions(d)
        cameras[str(c)] = {"R": R.tolist(), "orthogonality_deg": round(dev, 2),
                           "vanishing_points": {n: (v[:2] / v[2]).round(1).tolist() for n, v in (("z", z), ("h1", h1), ("h2", h2))}}
        und = undistort_image(images[c], best["k"])
        vis = und.copy()
        colors = [(0, 0, 255), (0, 200, 0), (255, 80, 0), (0, 220, 220)]
        segs_k = undistort_points(segs[c].reshape(-1, 2), best["k"], size).reshape(-1, 2, 2)
        for i, (vp, idx) in enumerate(vanishing_points(segs_k, np.random.default_rng(7))):
            for s in segs_k[idx]:
                cv2.line(vis, tuple(s[0].astype(int)), tuple(s[1].astype(int)), colors[i % 4], 2)
        cv2.imwrite(str(OUT / f"vp_cam{c:02d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    fs = np.array(list(best["f"].values()))
    gate = {"f_spread_ok": bool(np.nanmax(np.abs(fs / np.nanmedian(fs) - 1)) <= .05),
            "orthogonality_ok": bool(angles and max(angles.values()) <= 2.0)}
    out = config.seq_config(a.seq, "lens_vp")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sequence": a.seq, "image_size": list(size), "k0": a.k0,
                               "selected": {"k": best["k"], "f": f, **gate},
                               "cameras": cameras,
                               "sweep": [{k: v for k, v in r.items() if k != "triplet"} for r in sweep]}, indent=1),
                   encoding="utf-8")
    print(f"\nseçilen k={best['k']:+.2f}, f={f:.0f} px (düzeltilmiş), dik üçlü sapması "
          + ", ".join(f"cam{c}: {v:.1f}°" for c, v in angles.items()))
    print(f"kapı: f farkı <= %5 {'GEÇTİ' if gate['f_spread_ok'] else 'KALDI'}, "
          f"diklik <= 2° {'GEÇTİ' if gate['orthogonality_ok'] else 'KALDI'}")
    print(out)


if __name__ == "__main__":
    main()
