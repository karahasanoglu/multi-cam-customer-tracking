"""Sunum videosu ve canlı yayın için ortak çizim: yalnız masalar (dolu kırmızı, boş yeşil, ortak masa numarasıyla) ve
kişi kutuları. Kuyruk, kasa, ayna ve personel bölgeleri çizilmez."""
import cv2
import numpy as np

from cafe.tracking.draw import draw_label

FULL, EMPTY = (48, 48, 220), (70, 170, 40)  # BGR: dolu masa kırmızı, boş masa yeşil


def table_polygons(area, shared, scale):
    """{ortak masa: pane ölçeğinde çokgen}: kameranın kendi masa numaraları ortak numaraya çevrilir."""
    return {shared.get(t, t): (np.asarray(p, np.float32) * scale).astype(np.int32)
            for t, p in area.get("table", {}).items()}


def draw_tables(pane, polygons, occupied):
    """Masaları yarı saydam doldurur, kenarını ve ortasına "M<n>" etiketini çizer. occupied: dolu ortak masalar."""
    if not polygons:
        return
    layer = pane.copy()
    for t, p in polygons.items():
        cv2.fillPoly(layer, [p], FULL if t in occupied else EMPTY)
    cv2.addWeighted(layer, .22, pane, .78, 0, pane)
    for t, p in polygons.items():
        color = FULL if t in occupied else EMPTY
        cv2.polylines(pane, [p], True, color, 2, cv2.LINE_AA)
        text = f"M{t}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .62, 2)
        x, y = (int(v) for v in p.mean(0))
        cv2.rectangle(pane, (x - w // 2 - 5, y - h // 2 - 6), (x + w // 2 + 5, y + h // 2 + 6), color, -1)
        cv2.putText(pane, text, (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 2,
                    cv2.LINE_AA)


def draw_box(pane, box, text, color):
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(pane, (x1, y1), (x2, y2), color, 2)
    if text:
        draw_label(pane, text, x1, y1, color)
