"""One-parameter division model for wide-angle lens distortion.

r is the distance from the image centre divided by the half diagonal. A raw (distorted) point p maps to
c + (p - c) * (1 + k) / (1 + k r^2). The centre and the four corners stay where they are, so corrected points
remain inside the image. k < 0 corrects barrel distortion."""
import cv2
import numpy as np


def _frame(size):
    w, h = size
    return np.array([w / 2, h / 2]), np.hypot(w, h) / 2


def undistort_points(points, k, size):
    c, R = _frame(size)
    d = np.asarray(points, dtype=np.float64) - c
    r2 = np.sum(d * d, axis=-1, keepdims=True) / R ** 2
    denom = np.maximum(1.0 + k * r2, 1e-3)
    return c + d * (1.0 + k) / denom


def distort_points(points, k, size):
    c, R = _frame(size)
    u = np.asarray(points, dtype=np.float64) - c
    ru = np.linalg.norm(u, axis=-1, keepdims=True) / R
    if k == 0:
        return c + u
    # Solve k*ru*rd^2 - (1+k)*rd + ru = 0 for the root that tends to ru as k -> 0.
    disc = np.sqrt(np.maximum((1 + k) ** 2 - 4 * k * ru ** 2, 0))
    rd = np.where(ru > 1e-12, ((1 + k) - disc) / (2 * k * np.where(ru > 1e-12, ru, 1)), 0)
    scale = np.where(ru > 1e-12, rd / np.where(ru > 1e-12, ru, 1), (1 / (1 + k)))
    return c + u * scale


def undistort_image(image, k):
    h, w = image.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    src = distort_points(np.stack([xs, ys], -1).reshape(-1, 2), k, (w, h)).reshape(h, w, 2).astype(np.float32)
    return cv2.remap(image, src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
