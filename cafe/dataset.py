"""Cafe_Dataset.zip içindeki dosya adları ve GT ölçeği; GT ile tespit eşlemede kullanılan IoU."""
import numpy as np

GT_NAME = "Cafe_Dataset/evaluation/gt_tracks.txt"
FRAME_NAME = "Cafe_Dataset/Dataset/cafe/{cam}/{clip}/images/frames_{frame}.jpg"
GT_SCALE = 1.5  # GT 1280x720, kareler 1920x1080


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-6)
