"""Kamera kalibrasyonu için yardımcı görüntüler: insansız arka plan, SIFT nokta adayları, nokta kırpıntıları ve
kroki mozaiği. Çıktılar outputs/calibration/ altına yazılır."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from lens import undistort_image, undistort_points
from floor_plan import load_plan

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
    homografiyle taşınır (SIFT + MAGSAC). Kalibrasyonu başka sekansa aktarmak için configs/<seq>_transfer.json."""
    result = {"sequence": args.seq, "reference": args.reference, "k": args.k, "cameras": {}}
    for cam in args.cams:
        r = register(view(args.seq, cam), view(args.reference, cam), args.k)
        result["cameras"][str(cam)] = {key: r[key] for key in ("H", "inliers", "median_px")}
        print(f"cam{cam}: {r['inliers']}/{r['matches']} inlier, kayma {r['shift_px']:.1f} px, kalıntı medyan "
              f"{r['median_px']:.2f} px" + ("" if r["median_px"] <= 2 else "  (kapı 2 px KALDI)"))
    out = config.ROOT / "configs" / f"{args.seq}_transfer.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(out)


def crop(image, point, radius=90):
    x, y = map(int, point)
    padded = cv2.copyMakeBorder(image, radius, radius, radius, radius, cv2.BORDER_CONSTANT)
    patch = padded[y:y + 2 * radius, x:x + 2 * radius].copy()
    patch = cv2.resize(patch, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.drawMarker(patch, (2 * radius, 2 * radius), (0, 255, 255), cv2.MARKER_CROSS, 28, 2)
    return patch


def crops(args):
    pairs = json.loads(args.file.read_text(encoding="utf-8"))[args.key]
    images = [view(args.seq, c, args.frame) for c in args.cams]
    rows = []
    for k, pair in enumerate(pairs):
        row = np.hstack([crop(images[0], pair[0]), np.full((360, 6, 3), 255, np.uint8), crop(images[1], pair[1])])
        cv2.putText(row, str(k), (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
        rows.append(row)
    for page in range(0, len(rows), 8):
        out = OUT / f"{args.file.stem}_{args.key}_{page // 8 + 1}.jpg"
        cv2.imwrite(str(out), np.vstack(rows[page:page + 8]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(out)


def edge_pieces(image):
    """Canny kenar eğrilerinden 200 noktalık parçalar (bir eğride birden çok düz bölüm olabilir)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    contours, _ = cv2.findContours(cv2.Canny(gray, 40, 120), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pieces = []
    for contour in contours:
        points = contour.reshape(-1, 2).astype(float)
        if len(points) >= 300:
            pieces += [points[s:s + 200] for s in range(0, len(points) - 150, 150)]
    return pieces


def straightness(pieces, k, size):
    """Düzeltmeden sonra bir doğruya 0,6 px RMS içinde oturan parçaların toplam uzunluğu. Görüntü yeniden
    örneklenmez; böylece bulanıklık k=0 lehine ya da aleyhine yanlılık üretmez."""
    total = 0.0
    for points in pieces:
        u = undistort_points(points, k, size)
        sv = np.linalg.svd(u - u.mean(0), compute_uv=False) / np.sqrt(len(u))
        if sv[1] < .6 and sv[0] * 3.46 > 120:
            total += sv[0] * 3.46
    return total


def lens(args):
    """Kameralar aynı modelde varsayılır: k, kamera başına skorların (en iyiye göre normalize) toplamını
    en büyük yapan ortak değerdir."""
    path = config.ROOT / "configs" / "lens.json"
    images = {cam: view(args.seq, cam) for cam in args.cams}
    pieces = {cam: edge_pieces(image) for cam, image in images.items()}
    ks = np.round(np.arange(-.45, .11, .01), 3)
    table = {cam: np.array([straightness(p, k, images[cam].shape[1::-1]) for k in ks]) for cam, p in pieces.items()}
    joint = sum(v / v.max() for v in table.values())
    k = float(ks[int(np.argmax(joint))])
    for cam, v in table.items():
        print(f"cam{cam}: kendi en iyisi k={ks[int(np.argmax(v))]:+.2f}, ortak k'da skor {v[ks == k][0] / v.max():.2f}")
        cv2.imwrite(str(OUT / f"undistorted_cam{cam:02d}.jpg"), undistort_image(images[cam], k), [cv2.IMWRITE_JPEG_QUALITY, 85])
    data = {str(cam): {"k": k} for cam in args.cams}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"ortak k={k:+.2f} -> {path}")


def plan(args):
    """Her kameranın düzeltilmiş zemin görüntüsünü krokiye kuşbakışı çevirir ve üst üste bindirir."""
    data = json.loads(args.plan.read_text(encoding="utf-8"))
    cams = sorted(int(c) for c in data["cameras"])
    cameras = load_plan(args.plan, {c: [1920, 1080] for c in cams})
    pts = np.float64([q for c in data["cameras"].values() for _, q in c["fit"] + c.get("check", [])])
    lo, hi = pts.min(0) - args.margin, pts.max(0) + args.margin
    S = args.scale
    shift = np.array([[S, 0, -lo[0] * S], [0, S, -lo[1] * S], [0, 0, 1]])
    size = (int((hi[0] - lo[0]) * S), int((hi[1] - lo[1]) * S))
    tints = [(1, .6, .6), (.6, 1, .6), (.6, .6, 1), (1, 1, .5)]
    layers = []
    for c, tint in zip(cams, tints):
        img = undistort_image(view(data.get("sequence", "E_s01"), c), cameras[c].k)
        warped = cv2.warpPerspective(img, shift @ cameras[c].H, size)
        layers.append((warped * np.array(tint)).astype(np.uint8))
        cv2.imwrite(str(OUT / f"plan_cam{c:02d}.jpg"), warped, [cv2.IMWRITE_JPEG_QUALITY, 85])
    valid = [(l.sum(2) > 0).astype(np.float32)[..., None] for l in layers]
    mosaic = (sum(l.astype(np.float32) for l in layers) / np.maximum(sum(valid), 1)).astype(np.uint8)
    for x in range(int(np.ceil(lo[0])), int(hi[0]) + 1):
        cv2.line(mosaic, (int((x - lo[0]) * S), 0), (int((x - lo[0]) * S), size[1]), (90, 90, 90), 1)
    for y in range(int(np.ceil(lo[1])), int(hi[1]) + 1):
        cv2.line(mosaic, (0, int((y - lo[1]) * S)), (size[0], int((y - lo[1]) * S)), (90, 90, 90), 1)
    cv2.imwrite(str(OUT / "plan_mosaic.png"), mosaic)
    print(OUT / "plan_mosaic.png", f"1 m = {S} px")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("background", help="her 10. karenin medyanı")
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--cams", type=int, nargs="+", required=True)
    p = sub.add_parser("sift", help="iki arka plan arasında epipolar nokta adayları")
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--cams", type=int, nargs=2, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("seqreg", help="sekansı referans sekansa taşıyan homografi (configs/<seq>_transfer.json)")
    p.add_argument("--seq", required=True)
    p.add_argument("--reference", default="E_s01")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--k", type=float, default=-0.38, help="lens katsayısı (configs/<seq>_lens_vp.json)")
    p = sub.add_parser("crops", help="nokta çiftlerinin yan yana kırpıntıları")
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--cams", type=int, nargs=2, required=True)
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--key", default="fit")
    p.add_argument("--frame", type=int, help="arka plan yerine bu kare")
    p = sub.add_parser("lens", help="kamera başına bozulma katsayısı k (configs/lens.json)")
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--cams", type=int, nargs="+", required=True)
    p = sub.add_parser("plan", help="krokiye kuşbakışı mozaik (outputs/calibration/plan_mosaic.png)")
    p.add_argument("--plan", type=Path, default=config.ROOT / "configs" / "E_s01_plan.json")
    p.add_argument("--scale", type=float, default=80)
    p.add_argument("--margin", type=float, default=1.0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"background": background, "sift": sift, "seqreg": seqreg, "crops": crops, "lens": lens,
     "plan": plan}[args.command](args)


if __name__ == "__main__":
    main()
