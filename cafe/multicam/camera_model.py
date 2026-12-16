"""Pinhole camera with the one-parameter division lens of cafe/multicam/lens.py, for the four-camera floor calibration.

World coordinates are metres on the floor plan, Z up, floor at Z = 0. A world point X maps to corrected (undistorted)
pixels by K R (X - C); lens.distort_points maps those to raw pixels. The principal point is the image centre, which is
also the centre of the lens model."""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cafe.multicam.lens import distort_points, undistort_points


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

    @property
    def P(self):
        """3x4 projection matrix mapping world metres -> lens-corrected pixels."""
        return self.K @ np.column_stack([self.R, -self.R @ self.C])

    def undistort_view(self, box, kp):
        """Map a raw xyxy box and (17, 3) keypoints to lens-corrected pixels."""
        kp = kp.copy()
        kp[:, :2] = undistort_points(kp[:, :2], self.k, self.size)
        corners = undistort_points(
            np.float64([[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]]),
            self.k, self.size,
        )
        return np.array([*corners.min(0), *corners.max(0)]), kp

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


def save_cameras(path, sequence, cameras, **extra):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = {"sequence": sequence, "units": "m", **extra,
            "cameras": {str(c): cam.to_dict() for c, cam in sorted(cameras.items())}}
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_cameras(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(c): Camera.from_dict(d) for c, d in data["cameras"].items()}


TABLE_TOP_M = .75      # masa çokgenleri masa üstüne çizilir; zemin planına bu yükseklikte izdüşürülür
TABLE_MATCH_M = .8     # aynı masanın kameralardan izdüşümleri en çok bu kadar ayrık (D: <= .44 m; komşu masa >= 1.33 m)


@dataclass
class SequenceRig:
    """Calibrated cameras and shared table numbering of one sequence (single cameras.json load)."""
    sequence: str
    cameras: dict      # camera -> Camera
    tables: dict       # camera -> {local table: shared table}

    @property
    def camera_ids(self):
        return list(self.cameras)

    @property
    def lens(self):
        return {c: cam.k for c, cam in self.cameras.items()}

    @property
    def projections(self):
        return {c: cam.P for c, cam in self.cameras.items()}


def table_plan_centres(table_polygons, camera, z=TABLE_TOP_M):
    """{masa: zemin planında merkez (m)}: ham piksel çokgenleri, kalibre kamera modeliyle masa üstü düzlemine."""
    return {t: camera.to_plan(np.asarray(poly, float).reshape(-1, 2), z).mean(axis=0)
            for t, poly in table_polygons.items()}


def table_conflicts(centres, tables, max_dist=TABLE_MATCH_M):
    """Ortak numarası aynı ama zeminde birbirinden uzak masa çiftleri. centres: {kamera: {masa: merkez}};
    tables: {kamera: {masa: ortak masa}}. Dönüş: [(ortak masa, kamera a, masa a, kamera b, masa b, uzaklık)]."""
    by = {}
    for c, cs in centres.items():
        for t, p in cs.items():
            by.setdefault(tables.get(c, {}).get(t), []).append((c, t, p))
    out = []
    for s, views in by.items():
        for i, (ca, ta, pa) in enumerate(views):
            for cb, tb, pb in views[i + 1:]:
                d = float(np.linalg.norm(pa - pb))
                if s is not None and ca != cb and d > max_dist:
                    out.append((s, ca, ta, cb, tb, round(d, 2)))
    return out


def load_sequence_rig(cameras_path, tables_path, seq, cams, sizes):
    """Load calibrated per-camera models and shared table numbering for one sequence in a single disk read."""
    data = json.loads(Path(cameras_path).read_text(encoding="utf-8"))
    if data["sequence"] != seq:
        raise ValueError(f"{Path(cameras_path).name}: sekans {data['sequence']}, kaynak {seq}")
    models = {int(c): Camera.from_dict(d) for c, d in data["cameras"].items()}
    missing = [c for c in cams if c not in models]
    if missing:
        raise ValueError(f"{Path(cameras_path).name}: kalibrasyonu olmayan kamera: {missing}")
    selected = {}
    for c in cams:
        if list(models[c].size) != list(sizes[c]):
            raise ValueError(f"cam{c}: kalibrasyon görüntü boyutu kaynakla uyuşmuyor")
        selected[c] = models[c]
    raw = json.loads(Path(tables_path).read_text(encoding="utf-8"))
    tables = {c: {int(k): int(v) for k, v in raw.get(str(c), {}).items()} for c in cams}
    return SequenceRig(seq, selected, tables)
