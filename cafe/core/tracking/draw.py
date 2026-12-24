import cv2

from cafe import config

SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def draw_label(img, text, x, y, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y = max(y, h + 6)
    cv2.rectangle(img, (x, y - h - 6), (x + w + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_skeleton(img, kpts, color):
    visible = kpts[:, 2] >= config.KPT_CONF_THR
    for a, b in SKELETON:
        if visible[a] and visible[b]:
            pa = (int(kpts[a, 0]), int(kpts[a, 1]))
            pb = (int(kpts[b, 0]), int(kpts[b, 1]))
            cv2.line(img, pa, pb, color, 2)
    for x, y, _ in kpts[visible]:
        cv2.circle(img, (int(x), int(y)), 3, color, -1)


def draw_person(img, box, track_id, state, kpts, table=None):
    color = config.COLORS[state]
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if kpts is not None:
        draw_skeleton(img, kpts, color)
    text = f"ID {track_id}" + (f" {state}" if state else "") + (f" {table}" if table else "")
    draw_label(img, text, x1, y1, color)


def draw_info(img, frame_idx, n_frames, fps):
    draw_label(img, f"frame {frame_idx}/{n_frames}  {fps:.1f} FPS", 10, 35, (40, 40, 40))
