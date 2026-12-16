"""Kamera kalibrasyonu için yardımcı görüntüler: insansız arka plan, SIFT nokta adayları. Çıktılar outputs/calibration/ altına yazılır."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from cafe import config
from cafe.multicam.camera_model import load_cameras
from cafe.multicam.lens import undistort_points

OUT = config.OUT_DIR / "calibration"


def frame_paths(seq, cam):
    return sorted((config.DATA_DIR / seq / f"cam{cam:02d}" / "frames").glob("*.jpg"))


def background_path(seq, cam):
    return OUT / f"{seq}_cam{cam:02d}_bg.png"


def view(seq, cam, frame=None):
    """Arka plan görüntüsü; kare numarası verilirse o kare."""
    path = frame_paths(seq, cam)[frame - 1] if frame else background_path(seq, cam)
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"Okunamadı: {path} (önce 'background' çalıştırın)")
    return image


def background(args):
    for cam in args.cams:
        paths = frame_paths(args.seq, cam)[::10]
        stack = np.stack([cv2.imread(str(p)) for p in paths])
        cv2.imwrite(str(background_path(args.seq, cam)), np.median(stack, axis=0).astype(np.uint8))
        print(f"cam{cam}: {len(paths)} kareden arka plan")


def sift(args):
    a, b = (cv2.cvtColor(view(args.seq, c), cv2.COLOR_BGR2GRAY) for c in args.cams)
    detector = cv2.SIFT_create(nfeatures=8000)
    (ka, da), (kb, db) = detector.detectAndCompute(a, None), detector.detectAndCompute(b, None)
    matches = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .75 * n.distance]
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 3.0, .999, 10000)
    inliers = [(m.distance, i) for i, m in enumerate(matches) if mask is not None and mask[i]]
    cells, picked = {}, []
    h, w = a.shape
    for _, i in sorted(inliers):
        cell = (int(pa[i, 0] * 8 // w), int(pa[i, 1] * 6 // h))
        if cells.get(cell, 0) < 2:
            cells[cell] = cells.get(cell, 0) + 1
            picked.append([[round(float(v), 1) for v in pa[i]], [round(float(v), 1) for v in pb[i]]])
    args.out.write_text(json.dumps({"cameras": args.cams, "candidates": picked}, indent=1), encoding="utf-8")
    print(f"{len(matches)} eşleşme, {len(inliers)} inlier, {len(picked)} aday -> {args.out}")


def register(image, reference, k):
    """Lens-corrected pixels of image -> reference (same camera, only rotated): SIFT + MAGSAC homography."""
    detector = cv2.SIFT_create(nfeatures=6000)
    (ka, da), (kb, db) = (detector.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None) for im in (image, reference))
    if da is None or db is None:
        return None
    matches = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .7 * n.distance]
    if len(matches) < 8:
        return None
    size = image.shape[1::-1]
    pa = undistort_points(np.float64([ka[m.queryIdx].pt for m in matches]), k, size)
    pb = undistort_points(np.float64([kb[m.trainIdx].pt for m in matches]), k, size)
    H, mask = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, 3.0)
    if H is None:
        return None
    inl = mask.ravel() > 0
    err = np.linalg.norm(cv2.perspectiveTransform(pa[inl][None], H)[0] - pb[inl], axis=1)
    return {"H": H.tolist(), "inliers": int(inl.sum()), "matches": len(matches),
            "median_px": round(float(np.median(err)), 2),
            "shift_px": round(float(np.median(np.linalg.norm(pa[inl] - pb[inl], axis=1))), 1)}


def seqreg(args):
    """Kameralar sekanslar arasında yalnız dönmüş; bir sekansın düzeltilmiş pikselleri referans sekansa tek bir
    homografiyle taşınır (SIFT + MAGSAC). Kalibrasyonu başka sekansa aktarmak için scenes/<mekân>/<seq>/transfer.json."""
    k = args.k
    if k is None:
        cam_path = config.seq_config(args.reference, "cameras")
        k = float(next(iter(load_cameras(cam_path).values())).k) if cam_path.is_file() else -0.38
    result = {"sequence": args.seq, "reference": args.reference, "k": k, "cameras": {}}
    for cam in args.cams:
        r = register(view(args.seq, cam), view(args.reference, cam), k)
        if r is None:
            raise SystemExit(f"cam{cam}: {args.seq} ile referans {args.reference} arasında eşleşme bulunamadı")
        result["cameras"][str(cam)] = {key: r[key] for key in ("H", "inliers", "median_px")}
        print(f"cam{cam}: {r['inliers']}/{r['matches']} inlier, kayma {r['shift_px']:.1f} px, kalıntı medyan "
              f"{r['median_px']:.2f} px" + ("" if r["median_px"] <= 2 else "  (kapı 2 px KALDI)"))
    out = config.seq_config(args.seq, "transfer")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("background", help="her 10. karenin medyanı")
    p.add_argument("--seq", default="D_s01")
    p.add_argument("--cams", type=int, nargs="+", required=True)
    p = sub.add_parser("sift", help="iki arka plan arasında epipolar nokta adayları")
    p.add_argument("--seq", default="D_s01")
    p.add_argument("--cams", type=int, nargs=2, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("seqreg", help="sekansı referans sekansa taşıyan homografi (scenes/<mekân>/<seq>/transfer.json)")
    p.add_argument("--seq", required=True)
    p.add_argument("--reference", default="D_s01")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--k", type=float, default=None,
                   help="lens katsayısı (varsayılan: referans cameras.json'dan okunur)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"background": background, "sift": sift, "seqreg": seqreg}[args.command](args)


if __name__ == "__main__":
    main()
