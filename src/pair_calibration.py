"""Camera-pair calibration in reference-image pixels (second camera -> first)."""
import json

import cv2
import numpy as np


def project(matrix, point):
    value = matrix @ np.array([*point, 1.0])
    if not np.isfinite(value).all() or abs(value[2]) < 1e-9:
        raise ValueError("Nokta referans düzlemine yansıtılamıyor")
    return value[:2] / value[2]


def calibrate(seq, cams, sizes, fit, check, tables):
    if len(cams) != 2 or len(set(cams)) != 2 or len(sizes) != 2:
        raise ValueError("İki farklı kamera ve iki görüntü boyutu gerekli")
    if len(fit) < 6 or len(check) < 2:
        raise ValueError("En az altı kalibrasyon ve iki bağımsız kontrol çifti gerekli")
    if any(len(size) != 2 or min(size) <= 0 for size in sizes):
        raise ValueError("Geçersiz görüntü boyutu")
    points = np.asarray([*fit, *check], dtype=np.float32)
    if points.shape != (len(fit) + len(check), 2, 2) or not np.isfinite(points).all():
        raise ValueError("Geçersiz nokta çiftleri")
    for side, size in enumerate(sizes):
        p = points[:, side]
        if len(np.unique(p, axis=0)) != len(p) or np.any(p < 0) or np.any(p >= size):
            raise ValueError("Noktalar farklı ve görüntü içinde olmalı")
    if any(len(pair) != 2 or any(type(t) is not int or t < 1 for t in pair) for pair in tables):
        raise ValueError("Masa çiftleri iki pozitif yerel ID içermeli")
    if any(len({pair[i] for pair in tables}) != len(tables) for i in (0, 1)):
        raise ValueError("Bir yerel masa iki masaya atanamaz")
    ref, src = points[:len(fit)].transpose(1, 0, 2)
    tolerance = .01 * np.hypot(*sizes[0])
    H, _ = cv2.findHomography(src, ref, method=0)
    if H is None or np.linalg.matrix_rank(H) != 3:
        raise ValueError("Noktalar bir zemin düzlemi belirlemiyor")
    fit_errors = [float(np.linalg.norm(project(H, y) - x)) for x, y in zip(ref, src)]
    if max(fit_errors) > tolerance:
        raise ValueError(f"Kalibrasyon noktalarını düzeltin: {np.round(fit_errors, 1)} px")
    errors = [float(np.linalg.norm(project(H, p[1]) - p[0])) for p in points[len(fit):]]
    if max(errors) > tolerance:
        raise ValueError(f"Kontrol hataları {np.round(errors, 1)} px, sınır {tolerance:.1f} px")
    hulls = [cv2.convexHull(np.ascontiguousarray(p)).reshape(-1, 2).tolist() for p in (ref, src)]
    return dict(sequence=seq, cameras=list(cams), image_sizes=sizes, fit=fit, check=check, tables=tables,
                matrix=H.tolist(), overlap=hulls, fit_errors_px=fit_errors, check_errors_px=errors)


def load_calibration(path, seq, cams, sizes):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (seq, list(cams), sizes) != (data["sequence"], data["cameras"], data["image_sizes"]):
        raise ValueError("Kalibrasyon sekansı, kamera sırası veya görüntü boyutları kaynakla uyuşmuyor")
    return calibrate(seq, cams, sizes, data["fit"], data["check"], data["tables"])
