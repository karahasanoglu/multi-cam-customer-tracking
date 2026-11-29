"""Pinhole camera with the one-parameter division lens of src/lens.py, for the four-camera floor calibration.

World coordinates are metres on the floor plan, Z up, floor at Z = 0. A world point X maps to corrected (undistorted)
pixels by K R (X - C); lens.distort_points maps those to raw pixels. The principal point is the image centre, which is
also the centre of the lens model. plan_entry writes a camera in the configs/<seq>_plan.json format read by
floor_plan.load_plan."""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lens import distort_points, undistort_points


@dataclass
class Camera:
    f: float
    k: float
    R: np.ndarray      # world -> camera rotation
    C: np.ndarray      # camera centre, world metres
    size: tuple        # (width, height)

    @property
    def K(self):
        w, h = self.size
        return np.array([[self.f, 0, w / 2], [0, self.f, h / 2], [0, 0, 1.0]])

    def depth(self, X):
        return (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R[2]

    def project(self, X, raw=True):
        cam = (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R.T
        uv = cam[:, :2] / cam[:, 2:] * self.f + np.asarray(self.size, float) / 2
        return distort_points(uv, self.k, self.size) if raw else uv

    def plane_homography(self, z=0.0):
        """Plan (X, Y) metres on the horizontal plane at height z -> corrected pixels."""
        t = -self.R @ self.C
        return self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], z * self.R[:, 2] + t])

    def to_plan(self, raw_points, z=0.0):
        u = undistort_points(np.asarray(raw_points, float).reshape(-1, 2), self.k, self.size)
        return cv2.perspectiveTransform(u[None], np.linalg.inv(self.plane_homography(z)))[0]

    def to_dict(self):
        return dict(f=float(self.f), k=float(self.k), R=self.R.tolist(), C=self.C.tolist(), image_size=list(self.size))

    @classmethod
    def from_dict(cls, d):
        return cls(float(d["f"]), float(d["k"]), np.asarray(d["R"], float), np.asarray(d["C"], float),
                   tuple(d["image_size"]))


def rotation_from_directions(directions):
    """World->camera rotation whose world X, Y, Z axes are (nearest to) the given camera-frame directions.
    A vanishing point v of world axis i gives the direction ±K^-1 v, because K R e_i = K R[:, i]."""
    M = np.column_stack([np.asarray(d, float) / np.linalg.norm(d) for d in directions])
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        raise ValueError("Axis directions form a left-handed frame")
    return R


def plan_entry(camera, lo, hi, step=0.5, max_points=40, margin=30):
    """Floor grid points inside the camera image as load_plan fit/check pairs [[corrected px, plan metres], ...]."""
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, step), np.arange(lo[1], hi[1] + 1e-9, step))
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    pts = pts[camera.depth(pts) > .5]
    w, h = camera.size
    inside = lambda p: (p[:, 0] > margin) & (p[:, 0] < w - margin) & (p[:, 1] > margin) & (p[:, 1] < h - margin)
    corrected = camera.project(pts, raw=False)
    keep = inside(corrected)
    pts, corrected = pts[keep], corrected[keep]
    keep = inside(distort_points(corrected, camera.k, camera.size))
    pts, corrected = pts[keep], corrected[keep]
    if len(pts) < 5:
        raise ValueError("Camera sees fewer than five floor grid points")
    order = np.linspace(0, len(pts) - 1, min(len(pts), max_points)).round().astype(int)
    pairs = [[[round(float(v), 2) for v in corrected[i]], [round(float(v), 4) for v in pts[i, :2]]] for i in order]
    return {"k": float(camera.k), "image_size": list(camera.size), "source": "bundle",
            "fit": pairs[::2], "check": pairs[1::2]}


def save_cameras(path, sequence, cameras, **extra):
    data = {"sequence": sequence, "units": "m", **extra,
            "cameras": {str(c): cam.to_dict() for c, cam in sorted(cameras.items())}}
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_cameras(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(c): Camera.from_dict(d) for c, d in data["cameras"].items()}
