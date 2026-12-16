"""Stateless 2D/3D multi-camera geometry and vector helpers.

Shared across world tracking, offline tracklet clustering, QA metrics, and calibration tools so callers do not reach
into private helpers of WorldTracker.
"""
import numpy as np


def unit_vector(v):
    """Return a float64 unit-norm copy of vector v (safe at zero norm)."""
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-9)


def box_iou(a, b):
    """Intersection-over-union of two xyxy boxes."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def iou_matrix(a, b):
    """Pairwise IoU matrix (len(a), len(b)) for xyxy box arrays."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    bb = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def triangulate(P1, p1, P2, p2):
    """DLT triangulation from two projection matrices and lens-corrected pixels; None if degenerate or behind camera."""
    A = np.array([p1[0] * P1[2] - P1[0], p1[1] * P1[2] - P1[1],
                  p2[0] * P2[2] - P2[0], p2[1] * P2[2] - P2[1]])
    X = np.linalg.svd(A)[2][-1]
    if abs(X[3]) < 1e-12:
        return None
    X = X[:3] / X[3]
    for P in (P1, P2):
        if (P @ np.append(X, 1.0))[2] <= 0:
            return None
    return X


def reprojection_error(P, X, p):
    """Euclidean reprojection error (pixels) of 3D world point X in projection matrix P against pixel p."""
    q = P @ np.append(X, 1.0)
    return float(np.linalg.norm(q[:2] / q[2] - p))


def to_plane(P, point, z):
    """Back-project a lens-corrected pixel onto horizontal plane Z = z.

    Returns floor (x, y) in metres, or None when the ray is parallel to the plane (singular homography) or intersects
    the plane behind the camera (non-positive depth).
    """
    H = P[:, [0, 1, 3]] + z * P[:, [2]] @ np.array([[0.0, 0.0, 1.0]])
    try:
        q = np.linalg.solve(H, np.array([point[0], point[1], 1.0]))
    except np.linalg.LinAlgError:
        return None
    if abs(q[2]) <= 1e-12:
        return None
    xy = q[:2] / q[2]
    if (P @ np.array([xy[0], xy[1], z, 1.0]))[2] <= 0:
        return None
    return xy


def tables_conflict(o1, o2, *, require_known=False):
    """Whether two seated observations disagree on their shared table.

    When require_known is True (online match gating), a missing shared_table on either seated view is also rejected;
    otherwise missing table means unknown (staff / outside table polygon) rather than a contradiction.
    """
    if not (o1.posture == o2.posture == "Sitting"):
        return False
    if o1.shared_table is None or o2.shared_table is None:
        return bool(require_known)
    return o1.shared_table != o2.shared_table


def cosine_two_means(X, iters=10, min_cluster=1):
    """Cosine 2-means clustering on unit vectors X (N, D).

    Returns (labels, centre_a, centre_b), or (None, None, None) if a valid split meeting min_cluster does not exist.
    """
    X = np.asarray(X, float)
    if len(X) < 2 * min_cluster:
        return None, None, None
    a = X[0]
    b = X[int(np.argmin(X @ a))]
    lab = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        lab = (X @ b > X @ a).astype(int)
        n1 = int(lab.sum())
        if n1 < min_cluster or (len(X) - n1) < min_cluster:
            return None, None, None
        a = unit_vector(X[lab == 0].mean(axis=0))
        b = unit_vector(X[lab == 1].mean(axis=0))
    return lab, a, b
