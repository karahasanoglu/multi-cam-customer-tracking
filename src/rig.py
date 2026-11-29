"""Camera rig: every camera's ground plane tied to one reference camera, plus optional seated-person geometry."""
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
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


def ground_transfer(rig, src, dst):
    return np.linalg.inv(rig.to_reference[dst]) @ rig.to_reference[src]


def _hull(points):
    return cv2.convexHull(np.float32(points)).reshape(-1, 2)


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


def load_rig(path, seq, cams, sizes):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["sequence"] != seq:
        raise ValueError("Rig sekansı kaynakla uyuşmuyor")
    ref = int(data["reference"])
    if ref not in cams:
        raise ValueError("Referans kamera işlenen kameralar arasında olmalı")
    to_reference, hulls, ref_points = {ref: np.eye(3)}, {}, []
    for cam in cams:
        if cam == ref:
            continue
        chain = data["ground"].get(str(cam))
        if not chain:
            raise ValueError(f"cam{cam} için zemin kalibrasyonu yok")
        matrix, expected = np.eye(3), ref
        for k, name in enumerate(chain):
            raw = json.loads((path.parent / name).read_text(encoding="utf-8"))
            first, second = raw["cameras"]
            if first != expected:
                raise ValueError(f"cam{cam}: zemin zinciri kopuk ({name})")
            calib = load_calibration(path.parent / name, seq, [first, second], [sizes[first], sizes[second]])
            matrix = matrix @ np.asarray(calib["matrix"], dtype=float)
            if k == 0:
                ref_points += calib["overlap"][0]
            expected = second
        if expected != cam:
            raise ValueError(f"cam{cam}: zemin zinciri kopuk")
        to_reference[cam] = matrix
        hulls[cam] = np.float32(calib["overlap"][1])
    hulls[ref] = _hull(ref_points)
    tables = {cam: {int(k): int(v) for k, v in data.get("tables", {}).get(str(cam), {}).items()} for cam in cams}
    rig = Rig(seq, list(cams), ref, to_reference, hulls, tables, {})
    return _pairs(rig, [path.parent / name for name in data.get("epipolar", [])], seq, sizes)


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
