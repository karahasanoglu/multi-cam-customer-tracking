"""Fit and validate epipolar geometry in source-image pixels."""
import json
from pathlib import Path

import cv2
import numpy as np


REFERENCE_DIAGONAL = np.hypot(1920, 1080)


def _points(pairs, sizes):
    try:
        points = np.asarray(pairs, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid epipolar point pairs") from exc
    if points.ndim != 3 or points.shape[1:] != (2, 2) or not np.isfinite(points).all():
        raise ValueError("Invalid epipolar point pairs")
    for side, size in enumerate(sizes):
        xy = points[:, side]
        if np.any(xy < 0) or np.any(xy >= size) or len(np.unique(xy, axis=0)) != len(xy):
            raise ValueError("Epipolar points must be distinct and inside both images")
    return points


def _homogeneous(xy):
    return np.column_stack((xy, np.ones(len(xy))))


def epipolar_distances(matrix, pairs):
    """Return the perpendicular line distance in pixels in each image for each pair."""
    first, second = (_homogeneous(xy) for xy in np.asarray(pairs).transpose(1, 0, 2))
    first_lines = second @ matrix
    second_lines = first @ matrix.T
    offsets = np.abs(np.sum(first * first_lines, axis=1))[:, None]
    normals = np.column_stack([np.linalg.norm(lines[:, :2], axis=1)
                               for lines in (first_lines, second_lines)])
    return np.divide(offsets, normals, out=np.full_like(normals, np.inf), where=normals > 1e-12)


def _check_fit_geometry(points, limits):
    first, second = points.transpose(1, 0, 2)
    normalized = []
    for xy in (first, second):
        centered = xy - xy.mean(axis=0)
        scale = np.linalg.norm(centered, axis=1).mean()
        normalized.append(_homogeneous(centered * (np.sqrt(2) / scale)))
    a, b = normalized
    constraints = (b[:, :, None] * a[:, None, :]).reshape(-1, 9)
    singular_values = np.linalg.svd(constraints, compute_uv=False)
    if singular_values[7] <= 1e-4 * singular_values[0]:
        raise ValueError("Fit points are degenerate. Spread landmarks across both views and several depths.")

    # An unconstrained epipole can fit correspondences from a plane. Require
    # at least two inliers with parallax beyond the annotation noise.
    _, planar = cv2.findHomography(first, second, cv2.RANSAC, 2.5 * limits[1])
    if planar is not None and np.count_nonzero(planar) > len(points) - 2:
        raise ValueError("Fit needs noncoplanar landmarks. Add features at different depths and heights.")


def _rank_two(matrix):
    if matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    left, values, right = np.linalg.svd(matrix)
    if values[1] <= 3 * np.finfo(float).eps * values[0]:
        return None
    values[2] = 0
    return (left * (values / np.linalg.norm(values))) @ right


def fit_fundamental(fit, sizes):
    """Fit rank-two F for x_second.T @ F @ x_first from fit pairs only."""
    if len(fit) < 8:
        raise ValueError("At least eight epipolar fit pairs are required")
    points = _points(fit, sizes)
    limits = 4.0 * np.linalg.norm(sizes, axis=1) / REFERENCE_DIAGONAL
    first, second = (np.ascontiguousarray(xy) for xy in points.transpose(1, 0, 2))
    robust, _ = cv2.findFundamentalMat(first, second, cv2.USAC_MAGSAC, float(max(limits)), .999, 10000)
    robust = _rank_two(robust)
    if robust is None:
        raise ValueError("Could not fit epipolar geometry from these landmarks")
    inliers = np.all(epipolar_distances(robust, points) <= limits, axis=1)
    minimum_inliers = max(8, (3 * len(points) + 3) // 4)
    if np.count_nonzero(inliers) < minimum_inliers:
        raise ValueError("Too few consistent epipolar fit pairs. Check the annotated matches.")

    _check_fit_geometry(points[inliers], limits)
    refined, _ = cv2.findFundamentalMat(first[inliers], second[inliers], cv2.FM_8POINT)
    refined = _rank_two(refined)
    if refined is not None and np.all(epipolar_distances(refined, points[inliers]) <= limits):
        return refined
    return robust


def calibrate_fundamental(seq, cams, sizes, fit, check):
    """Fit F and validate independent pairs against both corresponding lines."""
    sizes = np.asarray(sizes, dtype=np.float64)
    if (not isinstance(seq, str) or not seq or len(cams) != 2 or cams[0] == cams[1]
            or sizes.shape != (2, 2) or not np.isfinite(sizes).all() or np.any(sizes <= 0)):
        raise ValueError("Epipolar calibration requires a sequence, two distinct cameras and their image sizes")
    if len(check) < 2:
        raise ValueError("At least two independent epipolar check pairs are required")
    pairs = _points([*fit, *check], sizes)
    matrix = fit_fundamental(fit, sizes)
    errors = epipolar_distances(matrix, pairs[len(fit):])
    limits = 12.0 * np.linalg.norm(sizes, axis=1) / REFERENCE_DIAGONAL
    if np.any(errors > limits):
        raise ValueError(f"Epipolar check errors {errors.max(axis=1).round(1)} px exceed tolerance")
    return matrix, errors


def load_fundamental(path, seq, cams, sizes):
    """Validate a correspondence file for this ordered pair and recompute F."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"sequence", "cameras", "image_sizes", "fit", "check"}
    if not isinstance(data, dict) or not required.issubset(data):
        raise ValueError("Epipolar calibration file is missing required fields")
    if not isinstance(data["fit"], list) or not isinstance(data["check"], list):
        raise ValueError("Epipolar fit and check fields must be lists of point pairs")
    if (data["sequence"], data["cameras"], data["image_sizes"]) != (seq, list(cams), np.asarray(sizes).tolist()):
        raise ValueError("Epipolar calibration sequence, camera order or image sizes do not match the source")
    matrix, _ = calibrate_fundamental(seq, cams, sizes, data["fit"], data["check"])
    return matrix


def _check_homography(matrix, sizes):
    # Evaluate conditioning in centered image coordinates so translations in
    # source pixels do not make a well-behaved mapping appear singular.
    frames = [np.array([[2 / w, 0, -1], [0, 2 / h, -1], [0, 0, 1]]) for w, h in sizes]
    if matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Tabletop transfer requires a finite 3x3 homography")
    scale = np.max(np.abs(matrix))
    if scale == 0:
        raise ValueError("Tabletop transfer has a degenerate homography")
    normalized = frames[1] @ (matrix / scale) @ np.linalg.inv(frames[0])
    if np.linalg.cond(normalized) > 1e5:
        raise ValueError("Tabletop transfer has a degenerate homography")


def _project_support(matrix, points, target_size):
    source = _homogeneous(points)
    values = source @ matrix.T
    depth = values[:, 2]
    if (np.min(np.abs(depth)) <= 1e-5 * np.max(np.abs(depth))
            or np.any(np.signbit(depth) != np.signbit(depth[0]))):
        raise ValueError("Tabletop transfer has an unstable projection across the annotated region")
    projected = values[:, :2] / depth[:, None]
    if not np.isfinite(projected).all() or np.any(np.abs(projected) > 4 * target_size):
        raise ValueError("Tabletop transfer projects outside a usable image region")
    return projected


def fit_tabletop(pairs, sizes):
    """Fit the first-to-second homography from corresponding tabletop landmarks."""
    sizes = np.asarray(sizes, dtype=np.float64)
    if sizes.shape != (2, 2) or not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Tabletop transfer requires two positive image sizes")
    if len(pairs) < 4:
        raise ValueError("At least four non-collinear tabletop pairs are required")
    points = _points(pairs, sizes)
    first, second = points.transpose(1, 0, 2)
    for xy, size in zip((first, second), sizes):
        normalized = xy / size
        spread = np.linalg.svd(normalized - normalized.mean(axis=0), compute_uv=False)
        if spread[1] < .005 or spread[1] < .02 * spread[0]:
            raise ValueError("Tabletop pairs are nearly collinear. Spread points across the tables.")
    matrix, _ = cv2.findHomography(first, second, method=0)
    _check_homography(matrix, sizes)
    _project_support(np.linalg.inv(matrix), points[:, 1], sizes[0])
    # Only the first-to-second transfer is used. The inverse magnifies click noise where the
    # second view sees the tables from farther away, so errors are measured in the second image.
    predicted = _project_support(matrix, points[:, 0], sizes[1])
    errors = np.linalg.norm(predicted - points[:, 1], axis=1)
    limit = 12 * np.linalg.norm(sizes[1]) / REFERENCE_DIAGONAL
    if np.any(errors > limit):
        raise ValueError(f"Tabletop pair errors {errors.round(1)} px exceed tolerance")
    return matrix


def load_seated_matrix(path, ground_matrix, sizes):
    """Load optional tabletop pairs and estimate a first-to-second shoulder-plane map."""
    if path is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Invalid epipolar calibration file")
    pairs = data.get("tabletop", [])
    if not isinstance(pairs, list):
        raise ValueError("Tabletop field must be a list of point pairs")
    if not pairs:
        return None
    sizes = np.asarray(sizes, dtype=np.float64)
    tabletop = fit_tabletop(pairs, sizes)
    ground = np.asarray(ground_matrix, dtype=np.float64)
    _check_homography(ground, sizes[::-1])
    ground = np.linalg.inv(ground / np.max(np.abs(ground)))
    # Parallel plane homographies differ by a rank-one update in a common
    # scale. At least two eigenvalues of inv(ground) @ tabletop share that scale.
    relative = np.linalg.solve(ground, tabletop)
    eigenvalues = np.linalg.eigvals(relative)
    # Click noise splits the shared double eigenvalue into a close conjugate pair; its real part is the scale.
    nearly_real = np.abs(eigenvalues.imag) <= .10 * np.abs(eigenvalues.real)
    scales = eigenvalues.real[nearly_real]
    if len(scales) < 2:
        raise ValueError("Could not align the scales of the ground and tabletop planes")
    scale = np.median(scales)
    if abs(scale) <= 1e-6 * np.max(np.abs(eigenvalues)):
        raise ValueError("Ground and tabletop planes have an unstable relative scale")
    shoulder = ground + 1.8 * (tabletop / scale - ground)
    _check_homography(shoulder, sizes)
    points = np.asarray(pairs, dtype=np.float64)
    _project_support(shoulder, points[:, 0], sizes[1])
    _project_support(np.linalg.inv(shoulder), points[:, 1], sizes[0])
    return shoulder / np.linalg.norm(shoulder)
