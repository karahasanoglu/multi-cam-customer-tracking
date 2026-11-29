"""Camera pair geometry for the calibrated pilot pair: ground transfer and optional seated-person geometry."""
import json
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from epipolar import load_fundamental, load_seated_matrix
from pair_calibration import load_calibration


@dataclass
class PairGeometry:
    ground: np.ndarray                 # 3x3, second-camera pixels -> first-camera pixels
    fundamental: np.ndarray | None     # x_second^T F x_first = 0
    seated_matrix: np.ndarray | None   # first -> second shoulder plane


@dataclass
class Rig:
    sequence: str
    cameras: list
    reference: int
    to_reference: dict                 # camera -> 3x3 (camera pixels -> reference pixels)
    hulls: dict                        # camera -> (N, 2) float32 calibrated ground region in its own pixels
    tables: dict                       # camera -> {local table: shared table}
    pairs: dict                        # (i, j), i < j -> PairGeometry
    lens: dict = field(default_factory=dict)  # camera -> k; set when the geometry is in lens-corrected pixels


def ground_transfer(rig, src, dst):
    return np.linalg.inv(rig.to_reference[dst]) @ rig.to_reference[src]


def _pairs(rig, epipolar_files, seq, sizes):
    """Ground transfer for every camera pair; epipolar geometry where a file is given for that ordered pair."""
    files = {}
    for path in epipolar_files:
        cams = json.loads(Path(path).read_text(encoding="utf-8"))["cameras"]
        if cams[0] > cams[1]:
            raise ValueError(f"{Path(path).name}: epipolar kamera sırası küçükten büyüğe olmalı")
        files[tuple(cams)] = path
    unknown = set(files) - set(combinations(sorted(rig.cameras), 2))
    if unknown:
        raise ValueError(f"Rig dışında kamera çifti için epipolar dosyası: {sorted(unknown)}")
    for i, j in combinations(sorted(rig.cameras), 2):
        ground = ground_transfer(rig, j, i)
        fundamental = seated = None
        if (i, j) in files:
            pair_sizes = [sizes[i], sizes[j]]
            fundamental = load_fundamental(files[(i, j)], seq, [i, j], pair_sizes)
            seated = load_seated_matrix(files[(i, j)], ground, pair_sizes)
        rig.pairs[(i, j)] = PairGeometry(ground, fundamental, seated)
    return rig


def rig_from_cameras(cameras_path, tables_path, seq, cams, sizes, reference=15, seated_height=1.1):
    """Rig from per-camera models (tools/bundle_calib.py). All geometry is in lens-corrected pixels (rig.lens has
    each camera's k): ground and seated-plane transfers are exact plane homographies, F comes from the poses.
    Seated people use the horizontal plane at seated_height metres (shoulders/head of a seated adult).
    A camera missing from the file takes part without
    geometry: its pairs have no transfers and are matched on appearance alone."""
    from camera_model import load_cameras
    from lens import undistort_points
    data = json.loads(Path(cameras_path).read_text(encoding="utf-8"))
    if data["sequence"] != seq:
        raise ValueError(f"{Path(cameras_path).name}: sekans {data['sequence']}, kaynak {seq}")
    models = {c: m for c, m in load_cameras(cameras_path).items() if c in cams}
    for c, m in models.items():
        if list(m.size) != list(sizes[c]):
            raise ValueError(f"cam{c}: kalibrasyon görüntü boyutu kaynakla uyuşmuyor")
    if not models:
        raise ValueError("Hiçbir kamera için kalibrasyon yok")
    raw = json.loads(Path(tables_path).read_text(encoding="utf-8"))
    tables = {c: {int(k): int(v) for k, v in raw.get(str(c), {}).items()} for c in cams}
    planes = {c: {z: m.plane_homography(z) for z in (0.0, seated_height)} for c, m in models.items()}
    hulls = {}
    for c in cams:
        w, h = sizes[c]
        border = np.float64([[x, 0] for x in np.linspace(0, w - 1, 20)] + [[w - 1, y] for y in np.linspace(0, h - 1, 12)]
                            + [[x, h - 1] for x in np.linspace(w - 1, 0, 20)] + [[0, y] for y in np.linspace(h - 1, 0, 12)])
        hulls[c] = np.float32(undistort_points(border, models[c].k, models[c].size) if c in models else border)
    if reference not in models:
        reference = min(models)
    to_reference = {c: planes[reference][0.0] @ np.linalg.inv(planes[c][0.0]) if c in models else np.eye(3)
                    for c in cams}
    rig = Rig(seq, list(cams), reference, to_reference, hulls, tables, {}, {c: m.k for c, m in models.items()})
    for i, j in combinations(sorted(cams), 2):
        if i not in models or j not in models:
            rig.pairs[(i, j)] = PairGeometry(None, None, None)
            continue
        a, b = models[i], models[j]
        R, t = b.R @ a.R.T, b.R @ (a.C - b.C)
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
        F = np.linalg.inv(b.K).T @ E @ np.linalg.inv(a.K)
        transfer = lambda z, src, dst: planes[dst][z] @ np.linalg.inv(planes[src][z])
        rig.pairs[(i, j)] = PairGeometry(transfer(0.0, j, i), F / np.linalg.norm(F), transfer(seated_height, i, j))
    return rig


def rig_from_pair(calibration, epipolar, seq, cams, sizes):
    """The two-camera pilot as a rig: the first camera is the reference."""
    calibration = Path(calibration)
    calib = load_calibration(calibration, seq, list(cams), [sizes[cams[0]], sizes[cams[1]]])
    if epipolar is None:
        sidecar = calibration.with_name(calibration.stem + "_epipolar.json")
        epipolar = sidecar if sidecar.exists() else None
    tables = {cams[i]: {pair[i]: pair[0] for pair in calib["tables"]} for i in (0, 1)}
    rig = Rig(seq, list(cams), cams[0], {cams[0]: np.eye(3), cams[1]: np.asarray(calib["matrix"], dtype=float)},
              {cams[i]: np.float32(calib["overlap"][i]) for i in (0, 1)}, tables, {})
    return _pairs(rig, [epipolar] if epipolar else [], seq, sizes)
