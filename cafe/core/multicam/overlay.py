"""Sunum videosu ve canlı yayın için ortak çizim: yalnız masalar (dolu kırmızı, boş yeşil, ortak masa numarasıyla) ve
kişi kutuları."""
import cv2
import numpy as np

from cafe.core.tracking.draw import draw_label

FULL, EMPTY = (48, 48, 220), (70, 170, 40)  # BGR: dolu masa kırmızı, boş masa yeşil


def table_polygons(area, shared, scale):
    """{ortak masa: pane ölçeğinde çokgen}: kameranın kendi masa numaraları ortak numaraya çevrilir."""
    return {shared.get(t, t): (np.asarray(p, np.float32) * scale).astype(np.int32)
            for t, p in area.get("table", {}).items()}


def draw_tables(pane, polygons, occupied):
    """Masaların ortasına yalnız "M<n>" yazar (alan, kenar ve etiket kutusu çizilmez); yazının rengi doluluğu gösterir.
    occupied: dolu ortak masalar."""
    for t, p in polygons.items():
        text = f"M{t}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .7, 2)
        x, y = (int(v) for v in p.mean(0))
        at = (x - w // 2, y + h // 2)
        cv2.putText(pane, text, at, cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(pane, text, at, cv2.FONT_HERSHEY_SIMPLEX, .7, FULL if t in occupied else EMPTY, 2, cv2.LINE_AA)


def draw_box(pane, box, text, color):
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(pane, (x1, y1), (x2, y2), color, 2)
    if text:
        draw_label(pane, text, x1, y1, color)
