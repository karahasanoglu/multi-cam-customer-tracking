"""Calibrated cameras of one sequence: lens coefficients, projection matrices and the shared table numbering."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cafe.multicam.camera_model import load_cameras


@dataclass
class Rig:
    sequence: str
    cameras: list
    tables: dict       # camera -> {local table: shared table}
    lens: dict         # camera -> k of the division lens model; geometry is in lens-corrected pixels
    projections: dict  # camera -> 3x4, world metres -> lens-corrected pixels


def rig_from_cameras(cameras_path, tables_path, seq, cams, sizes):
    """Rig from per-camera models (cafe/tools/bundle_calib.py, cafe/tools/transfer_seq.py). Every camera must have a model."""
    data = json.loads(Path(cameras_path).read_text(encoding="utf-8"))
    if data["sequence"] != seq:
        raise ValueError(f"{Path(cameras_path).name}: sekans {data['sequence']}, kaynak {seq}")
    models = load_cameras(cameras_path)
    missing = [c for c in cams if c not in models]
    if missing:
        raise ValueError(f"{Path(cameras_path).name}: kalibrasyonu olmayan kamera: {missing}")
    for c in cams:
        if list(models[c].size) != list(sizes[c]):
            raise ValueError(f"cam{c}: kalibrasyon görüntü boyutu kaynakla uyuşmuyor")
    raw = json.loads(Path(tables_path).read_text(encoding="utf-8"))
    tables = {c: {int(k): int(v) for k, v in raw.get(str(c), {}).items()} for c in cams}
    return Rig(seq, list(cams), tables, {c: models[c].k for c in cams},
               {c: models[c].K @ np.column_stack([models[c].R, -models[c].R @ models[c].C]) for c in cams})
