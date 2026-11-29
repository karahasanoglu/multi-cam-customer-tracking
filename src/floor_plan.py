"""Her kamerayı kafenin yaklaşık 2B krokisine (metre) bağlayan homografiler.

Kroki ölçüleri tahminidir; sonuç yalnız kaba konum kontrolü (yaklaşık 1,5 m) için kullanılır. Noktalar lens bozulması
düzeltilmiş piksellerde verilir (src/lens.py); to_plan ham pikseli önce düzeltir, sonra krokiye taşır."""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lens import undistort_points

MAX_ERROR_M = 0.75


@dataclass
class PlanCamera:
    H: np.ndarray      # corrected pixels -> plan metres
    k: float
    size: tuple

    def to_plan(self, raw_points):
        corrected = undistort_points(np.asarray(raw_points, dtype=np.float64).reshape(-1, 2), self.k, self.size)
        return cv2.perspectiveTransform(corrected[None], self.H)[0]


def load_plan(path, sizes):
    """Dönüş: {kamera: PlanCamera}. Uyum ya da kontrol noktası hatası 0.75 m'yi aşan kamera için ValueError."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cameras = {}
    for name, cam in data.get("cameras", {}).items():
        c = int(name)
        if c not in sizes:
            continue
        if list(cam["image_size"]) != list(sizes[c]):
            raise ValueError(f"cam{c}: kroki görüntü boyutu kaynakla uyuşmuyor")
        fit, check = np.float64(cam["fit"]), np.float64(cam.get("check", []))
        # Referans kamera krokiyi tanımlar (4 köşe tam eşleşir); diğerleri bağımsız kontrol noktası ister.
        if len(fit) < 4 or (len(check) < 1 and not cam.get("reference")):
            raise ValueError(f"cam{c}: en az 4 uyum ve 1 kontrol noktası gerekli")
        H, _ = cv2.findHomography(fit[:, 0], fit[:, 1], method=0)
        if H is None:
            raise ValueError(f"cam{c}: homografi hesaplanamadı")
        for label, pts in (("uyum", fit), ("kontrol", check)):
            if not len(pts):
                continue
            err = np.linalg.norm(cv2.perspectiveTransform(pts[None, :, 0], H)[0] - pts[:, 1], axis=1)
            if err.max() > MAX_ERROR_M:
                raise ValueError(f"cam{c}: {label} hatası {err.round(2)} m, sınır {MAX_ERROR_M} m")
        cameras[c] = PlanCamera(H, float(cam.get("k", 0.0)), tuple(sizes[c]))
    return cameras
