"""Arka plan görüntüleri ve aynı kameranın iki görüntüsünü eşleme."""
import cv2
import numpy as np

from cafe import config
from cafe.core.multicam.lens import undistort_points

OUT = config.OUT_DIR / "calibration"


def frame_paths(seq, cam):
    return sorted((config.sequence_dir(seq) / f"cam{cam:02d}" / "frames").glob("*.jpg"))


def background_path(seq, cam):
    return OUT / f"{seq}_cam{cam:02d}_bg.png"


def view(seq, cam, frame=None):
    """Arka plan görüntüsü; kare numarası verilirse o kare."""
    path = frame_paths(seq, cam)[frame - 1] if frame else background_path(seq, cam)
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"Okunamadı: {path} (önce 'background' çalıştırın)")
    return image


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
