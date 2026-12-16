"""Sahne sahne dikey (1080x1920) tanıtım videosu: her sahne tek bir özelliği anlatır (müşteri sayısı, kameralar arası aynı
kişi, masada oturma süreleri, masanın boşalması, sırada bekleme, salonun özeti). Masa ve sıra sahnelerinde görüntü ilgili
bölgeye yakınlaşır; anlatılan kişi parlatılır, diğerleri soluklaşır. Yüzler bulanıklaştırılır.

Sahnelerin anları ve kişileri SCENES içinde, kesite göre seçilir. <ad>/tracks.csv ve <ad>/stats/ (table_stats) gerekir;
kareler veri setinden okunur.

    python -m cafe.tools.make_demo --run outputs/multicam/D_k01_cam15_cam16 --seq D_k01 --out demo.mp4
"""
import argparse
import colorsys
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from cafe import config
from cafe.tracking import zones

W, H, FPS = 1080, 1920, 30
FONT, BOLD = "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"
CYAN, RED, GREEN, AMBER = (34, 211, 238), (239, 68, 68), (34, 197, 94), (251, 191, 36)
WHITE, MUTED = (255, 255, 255), (148, 163, 184)
PANE_X, PANE_W = 40, W - 80
STACK = (320, 902)            # iki kamera alt alta: üst kenarlar
STACK_H = 562
ZOOM_Y, ZOOM_H = 320, 1000    # yakınlaşan tek kamera

# (başlık satırları [(metin, renk)], tür, kamera(lar), kaynak başlangıç / bitiş sn, süre sn, ayrıntılar)
SCENES = [
    dict(title=[[("Kafenizde şu an", WHITE)], [("kaç müşteri", CYAN), (" var?", WHITE)]],
         kind="count", t0=0.0, t1=4.0, dur=4.0),
    dict(title=[[("Kamera değişse de", WHITE)], [("müşteri ", WHITE), ("aynı", CYAN), (" kalır.", WHITE)]],
         kind="same", gid=6, t0=34.0, t1=41.0, dur=5.0),
    dict(title=[[("Kim ne kadar ", WHITE), ("oturdu,", CYAN)], [("saniye saniye.", WHITE)]],
         kind="seats", cam=16, table=2, t0=50.0, t1=60.0, dur=5.0),
    dict(title=[[("Masa ", WHITE), ("boşaldığı an", GREEN)], [("ekranınızda.", WHITE)]],
         kind="empty", cam=15, table=1, t0=28.0, t1=46.0, dur=6.0),
    dict(title=[[("Sırada ", WHITE), ("bekleme süresi", AMBER)], [("ölçülüyor.", WHITE)]],
         kind="queue", cam=16, t0=59.0, t1=77.0, dur=6.0),
    dict(title=[[("Tüm salon,", WHITE)], [("tek ekranda.", CYAN)]],
         kind="overview", t0=60.0, t1=66.0, dur=6.0),
]


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def gid_color(gid):
    r, g, b = colorsys.hsv_to_rgb((gid * .618034) % 1, .75, .95)
    return round(r * 255), round(g * 255), round(b * 255)


def background():
    y = np.linspace(0, 1, H)[:, None, None]
    top, bottom = np.array([14, 30, 58]), np.array([8, 14, 30])
    return Image.fromarray(np.broadcast_to(top * (1 - y) + bottom * y, (H, W, 3)).astype(np.uint8))


def blur_faces(frame, rows):
    """Takipçinin kutularının üst kısmı (baş)."""
    for r in rows.itertuples():
        x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
        w, h = x2 - x1, y2 - y1
        hx1, hx2 = max(0, x1 + int(.15 * w)), min(frame.shape[1], x2 - int(.15 * w))
        hy1, hy2 = max(0, y1), min(frame.shape[0], y1 + int(min(.25 * h, .7 * w)))
        if hx2 - hx1 >= 4 and hy2 - hy1 >= 4:
            frame[hy1:hy2, hx1:hx2] = pixelate(frame[hy1:hy2, hx1:hx2])
    return frame


def pixelate(roi):
    small = cv2.resize(roi, (max(1, roi.shape[1] // 12), max(1, roi.shape[0] // 12)), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.resize(small, roi.shape[1::-1], interpolation=cv2.INTER_LINEAR), (0, 0), 3)


def rounded(img, radius):
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, img.size[0] - 1, img.size[1] - 1], radius, fill=255)
    out = Image.new("RGBA", img.size)
    out.paste(img, (0, 0), mask)
    return out


def pill(draw, xy, text, fg, bg, size=30, bold=True, outline=None, pad=(22, 10)):
    f = font(size, bold)
    w = draw.textlength(text, font=f)
    x, y = xy
    box = [x, y, x + w + 2 * pad[0], y + size + 2 * pad[1]]
    draw.rounded_rectangle(box, (box[3] - box[1]) // 2, fill=bg, outline=outline, width=3 if outline else 0)
    draw.text((x + pad[0], y + pad[1] - size * .12), text, font=f, fill=fg)
    return box


class Story:
    """Kesitin süreleri (table_stats çıktıları): oturuşlar, bekleme, masa dönemleri."""

    def __init__(self, stats):
        self.sits = pd.read_csv(stats / "oturuslar.csv")
        self.waits = pd.read_csv(stats / "kuyruk.csv")
        self.periods = pd.read_csv(stats / "donemler.csv")
        self.tables = pd.read_csv(stats / "masalar.csv")

    def seat(self, gid, t):
        s = self.sits[(self.sits.global_id == gid) & (self.sits.baslangic_sn <= t) & (t < self.sits.bitis_sn)]
        return None if s.empty else (int(s.masa.iloc[0]), t - s.baslangic_sn.iloc[0])

    def waiting(self, gid, t):
        s = self.waits[(self.waits.global_id == gid) & (self.waits.baslangic_sn <= t) & (t < self.waits.bitis_sn)]
        return None if s.empty else t - s.baslangic_sn.iloc[0]

    def table(self, table, t):
        p = self.periods[(self.periods.masa == table) & (self.periods.baslangic_sn <= t)]
        return None if p.empty else (p.iloc[-1].durum, t - p.iloc[-1].baslangic_sn)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def fit(box, aspect, size=(1920, 1080), margin=.12):
    """box'ı (x0, y0, x1, y1) payla genişletip aspect (en / boy) oranına getirir, görüntüye sığdırır."""
    x0, y0, x1, y1 = box
    w, h = (x1 - x0) * (1 + 2 * margin), (y1 - y0) * (1 + 2 * margin)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    w, h = min(w, size[0]), min(h, size[1])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cx, cy = np.clip(cx, w / 2, size[0] - w / 2), np.clip(cy, h / 2, size[1] - h / 2)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def full_crop(aspect, size=(1920, 1080)):
    return fit((0, 0, *size), aspect, size, margin=0)


class Source:
    def __init__(self, run, seq):
        self.tracks = pd.read_csv(run / "tracks.csv").dropna(subset=["global_id"])
        self.tracks["global_id"] = self.tracks.global_id.astype(int)
        self.times = self.tracks.groupby("frame").time_sec.first().sort_index()
        self.by = {k: g for k, g in self.tracks.groupby(["frame", "camera"])}
        self.seq = seq
        self.cache = {}
        self.areas = {}
        for c in sorted(self.tracks.camera.unique()):
            path = config.zones_path(seq, c)
            self.areas[c] = zones.load(path if path.is_file() else None, (1920, 1080))

    def frame_at(self, t):
        return int(self.times.index[max(0, self.times.searchsorted(t, side="right") - 1)])

    def rows(self, f, c):
        return self.by.get((f, c), self.tracks.iloc[:0])

    def image(self, f, c):
        if (f, c) not in self.cache:
            if len(self.cache) > 16:
                self.cache.clear()
            im = cv2.imread(str(config.DATA_DIR / self.seq / f"cam{c:02d}" / "frames" / f"{f:06d}.jpg"))
            self.cache[(f, c)] = blur_all_faces(blur_faces(im, self.rows(f, c)))
        return self.cache[(f, c)]


_pose = []


def blur_all_faces(im):
    """Takipçinin kutu çizmediği kişilerin de yüzü: poz modelinin yüz noktaları (burun, gözler, kulaklar) çevresi."""
    if not _pose:
        from ultralytics import YOLO
        _pose.append(YOLO(str(config.POSE_MODEL)))
    result = _pose[0].predict(im, imgsz=config.IMGSZ, conf=.15, verbose=False)[0]
    if result.keypoints is None:
        return im
    for kp, box in zip(result.keypoints.data.cpu().numpy(), result.boxes.xyxy.cpu().numpy()):
        face = kp[:5][kp[:5, 2] > .2, :2]
        if not len(face):
            continue
        cx, cy = face.mean(0)
        r = max(np.ptp(face, axis=0).max() * 1.3, (box[2] - box[0]) * .22, 18)
        x1, y1 = int(max(0, cx - r)), int(max(0, cy - r * 1.2))
        x2, y2 = int(min(im.shape[1], cx + r)), int(min(im.shape[0], cy + r))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        im[y1:y2, x1:x2] = pixelate(im[y1:y2, x1:x2])
    return im


def view(src, f, c, crop, size):
    """Kameranın crop bölgesi size boyutunda; (PIL görüntü, kaynak -> görüntü dönüşümü)."""
    x0, y0, x1, y1 = crop
    sx, sy = size[0] / (x1 - x0), size[1] / (y1 - y0)
    m = np.float32([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]])
    im = cv2.warpAffine(src.image(f, c), m, size, flags=cv2.INTER_LINEAR)
    img = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return img, (lambda x, y: (x * sx - x0 * sx, y * sy - y0 * sy)), sx


def tag(draw, xy, text, fg, bg=(10, 15, 30, 220), size=26, outline=None, check=False):
    f = font(size, True)
    w = draw.textlength(text, font=f)
    x, y = xy
    tick = size if check else 0
    draw.rounded_rectangle([x, y, x + w + 20 + tick, y + size + 14], 8, fill=bg, outline=outline,
                           width=2 if outline else 0)
    if check:
        h = size * .5
        draw.line([(x + 10, y + 7 + h), (x + 10 + h * .45, y + 7 + h * 1.4), (x + 10 + h * 1.2, y + 7 + h * .3)],
                  fill=GREEN, width=4)
    draw.text((x + 10 + tick, y + 4), text, font=f, fill=fg)


def boxes(draw, rows, to, alpha=200, label=22, width=3):
    for r in rows.itertuples():
        x1, y1 = to(r.x1, r.y1)
        x2, y2 = to(r.x2, r.y2)
        color = gid_color(r.global_id)
        draw.rectangle([x1, y1, x2, y2], outline=color + (alpha,), width=width)
        if label:
            f = font(label, True)
            w = draw.textlength(f"G{r.global_id}", font=f)
            draw.rounded_rectangle([x1, y1 - label - 8, x1 + w + 12, y1], 5, fill=color + (alpha,))
            draw.text((x1 + 6, y1 - label - 6), f"G{r.global_id}", font=f, fill=(10, 15, 30))


def glow(draw, xy, color, width=4):
    x1, y1, x2, y2 = xy
    for k, a in ((14, 40), (9, 80), (5, 140)):
        draw.rectangle([x1 - k, y1 - k, x2 + k, y2 + k], outline=color + (a,), width=4)
    draw.rectangle([x1, y1, x2, y2], outline=color + (255,), width=width)


def spotlight(img, rects):
    """Görüntüyü soluklaştırır, rects (görüntü pikseli) bölgelerini parlak bırakır."""
    mask = Image.new("L", img.size, 150)
    md = ImageDraw.Draw(mask)
    for x1, y1, x2, y2 in rects:
        md.rectangle([x1 - 6, y1 - 6, x2 + 6, y2 + 6], fill=0)
    img.paste(Image.new("RGB", img.size, (5, 10, 25)), (0, 0), mask)
    return img


def polygon(draw, poly, to, color, fill=50, width=4):
    pts = [to(*p) for p in poly]
    draw.polygon(pts, outline=color + (235,), fill=color + (fill,), width=width)
    return pts


def place(canvas, img, xy, radius=24, edge=CYAN):
    x, y = xy
    frame = Image.new("RGBA", (img.size[0] + 12, img.size[1] + 12), (0, 0, 0, 0))
    ImageDraw.Draw(frame).rounded_rectangle([0, 0, img.size[0] + 11, img.size[1] + 11], radius + 4,
                                            outline=edge + (150,), width=4)
    canvas.paste(frame, (x - 6, y - 6), frame)
    pane = rounded(img, radius)
    canvas.paste(pane, (x, y), pane)


def header(canvas, scene, k):
    draw = ImageDraw.Draw(canvas, "RGBA")
    box = pill(draw, (40, 70), "     AI MÜŞTERİ TAKİBİ", WHITE, (255, 255, 255, 18), size=26,
               outline=(255, 255, 255, 60))
    draw.ellipse([box[0] + 20, box[1] + 19, box[0] + 34, box[1] + 33], fill=RED)
    shift = 30 * (1 - ease(k / (FPS * .4)))
    for i, line in enumerate(scene["title"]):
        x = 40
        for text, color in line:
            f = font(70, True)
            draw.text((x, 135 + i * 82 + shift), text, font=f, fill=color)
            x += draw.textlength(text, font=f)


def caption(draw, y, parts, size=34):
    f = font(size, True)
    total = sum(draw.textlength(t, font=f) for t, _ in parts)
    x = (W - total) / 2
    for text, color in parts:
        draw.text((x, y), text, font=f, fill=color)
        x += draw.textlength(text, font=f)


def chip(draw, center, text, color, size=34, solid=True):
    f = font(size, True)
    w = draw.textlength(text, font=f)
    x, y = center[0] - w / 2 - 30, center[1]
    draw.rounded_rectangle([x, y, x + w + 60, y + size + 26], (size + 26) // 2,
                           fill=color + ((255,) if solid else (40,)), outline=color + (255,), width=3)
    draw.text((x + 30, y + 10), text, font=f, fill=WHITE)


def toast(draw, xy, lines, color):
    f1, f2 = font(30, True), font(24)
    w = max(draw.textlength(lines[0], font=f1), draw.textlength(lines[1], font=f2) if len(lines) > 1 else 0)
    x, y = xy[0] - w / 2 - 50, xy[1]
    h = 62 if len(lines) == 1 else 96
    draw.rounded_rectangle([x, y, x + w + 80, y + h], 24, fill=(255, 255, 255, 245))
    draw.ellipse([x + 22, y + 22, x + 40, y + 40], fill=color)
    draw.text((x + 54, y + 12), lines[0], font=f1, fill=(15, 23, 42))
    if len(lines) > 1:
        draw.text((x + 54, y + 54), lines[1], font=f2, fill=(71, 85, 105))


def speed_pill(draw, xy, speed):
    if speed > 1.05:
        tag(draw, xy, f"{speed:.0f}x" if abs(speed - round(speed)) < .1 else f"{speed:.1f}x", WHITE,
            bg=(0, 0, 0, 160), size=24)


class Demo:
    def __init__(self, run, seq):
        self.src = Source(run, seq)
        self.story = Story(run / "stats")
        self.bg = background()
        self.cams = sorted(self.src.tracks.camera.unique())[:2]

    def stacked(self, canvas, f, draw_pane):
        aspect = PANE_W / STACK_H
        for c, y in zip(self.cams, STACK):
            img, to, _ = view(self.src, f, c, full_crop(aspect), (PANE_W, STACK_H))
            draw_pane(img, to, c)
            place(canvas, img, (PANE_X, y))
            pill(ImageDraw.Draw(canvas, "RGBA"), (PANE_X + 16, y + 14), f"CAM {c}", WHITE, (0, 0, 0, 150), size=22,
                 pad=(14, 6))

    def count(self, canvas, scene, t, k, f):
        def pane(img, to, c):
            boxes(ImageDraw.Draw(img, "RGBA"), self.src.rows(f, c), to, alpha=150, label=0, width=2)
        self.stacked(canvas, f, pane)
        draw = ImageDraw.Draw(canvas, "RGBA")
        n = self.src.tracks[self.src.tracks.frame == f].global_id.nunique()
        shown = round(n * ease(k / (FPS * 1.5)))
        caption(draw, 1500, [(f"{shown}", CYAN), (" müşteri", WHITE)], size=96)
        caption(draw, 1640, [("Yapay zekâ ", MUTED), ("her saniye", WHITE), (" izliyor.", MUTED)], size=34)

    def same(self, canvas, scene, t, k, f):
        gid = scene["gid"]

        def pane(img, to, c):
            rows = self.src.rows(f, c)
            me = rows[rows.global_id == gid]
            rects = [(*to(r.x1, r.y1), *to(r.x2, r.y2)) for r in me.itertuples()]
            spotlight(img, rects)
            draw = ImageDraw.Draw(img, "RGBA")
            boxes(draw, rows[rows.global_id != gid], to, alpha=70, label=0, width=2)
            for x1, y1, x2, y2 in rects:
                glow(draw, (x1, y1, x2, y2), CYAN)
                tag(draw, (x1, y1 - 46), f"G{gid}", (10, 15, 30), bg=CYAN + (255,), size=26)
                if c == self.cams[1] and k > FPS * 1.5:
                    tag(draw, (x2 + 14, y1 + 10), "AYNI KİŞİ", (10, 15, 30), bg=(255, 255, 255, 245), size=28, check=True)
        self.stacked(canvas, f, pane)
        draw = ImageDraw.Draw(canvas, "RGBA")
        caption(draw, 1500, [(f"cam{self.cams[0]}: ", MUTED), (f"G{gid}", CYAN), ("   ·   ", MUTED),
                             (f"cam{self.cams[1]}: ", MUTED), (f"G{gid}", CYAN)], size=40)
        caption(draw, 1580, [("Kişi bir kameradan çıkıp öbürüne girse de ", MUTED), ("kimliği aynı.", WHITE)], size=30)

    def zoomed(self, canvas, scene, k, f, target):
        """Tek kamera: tam görüntüden target bölgesine yakınlaşan pane; (img, to) döndürür, yerleştirmeyi çağıran yapar."""
        aspect = PANE_W / ZOOM_H
        crop = full_crop(aspect) + (fit(target, aspect) - full_crop(aspect)) * ease(k / (FPS * 1.0))
        return view(self.src, f, scene["cam"], crop, (PANE_W, ZOOM_H))

    def table_box(self, cam, table, extra=()):
        poly = np.asarray(self.src.areas[cam]["table"][table], float)
        pts = np.vstack([poly, *[np.array([[r.x1, r.y1], [r.x2, r.y2]]) for r in extra]]) if len(extra) else poly
        return (*pts.min(0), *pts.max(0))

    def seats(self, canvas, scene, t, k, f):
        cam, table = scene["cam"], scene["table"]
        mid = self.src.frame_at((scene["t0"] + scene["t1"]) / 2)
        rows_mid = self.src.rows(mid, cam)
        seated_mid = [r for r in rows_mid.itertuples() if (self.story.seat(r.global_id, self.src.times[mid]) or
                                                          (None,))[0] == table]
        img, to, s = self.zoomed(canvas, scene, k, f, self.table_box(cam, table, seated_mid))
        rows = self.src.rows(f, cam)
        here = [r for r in rows.itertuples() if (self.story.seat(r.global_id, t) or (None,))[0] == table]
        spotlight(img, [(*to(r.x1, r.y1), *to(r.x2, r.y2)) for r in here])
        draw = ImageDraw.Draw(img, "RGBA")
        polygon(draw, self.src.areas[cam]["table"][table], to, CYAN, fill=45)
        for r in here:
            x1, y1 = to(r.x1, r.y1)
            x2, y2 = to(r.x2, r.y2)
            glow(draw, (x1, y1, x2, y2), gid_color(r.global_id), width=3)
            tag(draw, (x1, max(4, y1 - 50)), f"G{r.global_id} · {clock(self.story.seat(r.global_id, t)[1])}",
                WHITE, bg=(10, 15, 30, 230), size=30, outline=CYAN + (255,))
        speed_pill(draw, (PANE_W - 90, 16), (scene["t1"] - scene["t0"]) / scene["dur"])
        place(canvas, img, (PANE_X, ZOOM_Y))
        pill(ImageDraw.Draw(canvas, "RGBA"), (PANE_X + 16, ZOOM_Y + 14), f"CAM {cam}", WHITE, (0, 0, 0, 150),
             size=22, pad=(14, 6))
        draw = ImageDraw.Draw(canvas, "RGBA")
        chip(draw, (W / 2, ZOOM_Y + ZOOM_H + 50), f"MASA {table} · {len(here)} kişi oturuyor", CYAN, solid=False)
        avg = self.story.tables.set_index("masa").ort_oturma_sn.get(table)
        if avg == avg and avg is not None:
            caption(draw, ZOOM_Y + ZOOM_H + 150, [("Bu masada ortalama oturma ", MUTED), (clock(avg), WHITE)], size=32)

    def empty(self, canvas, scene, t, k, f):
        cam, table = scene["cam"], scene["table"]
        img, to, s = self.zoomed(canvas, scene, k, f, self.table_box(cam, table))
        draw = ImageDraw.Draw(img, "RGBA")
        state = self.story.table(table, t)
        full = bool(state) and state[0] == "dolu"
        boxes(draw, self.src.rows(f, cam), to, alpha=150, label=24, width=3)
        polygon(draw, self.src.areas[cam]["table"][table], to, RED if full else GREEN, fill=60 if full else 70, width=5)
        speed_pill(draw, (PANE_W - 90, 16), (scene["t1"] - scene["t0"]) / scene["dur"])
        place(canvas, img, (PANE_X, ZOOM_Y), edge=RED if full else GREEN)
        draw = ImageDraw.Draw(canvas, "RGBA")
        pill(draw, (PANE_X + 16, ZOOM_Y + 14), f"CAM {cam}", WHITE, (0, 0, 0, 150), size=22, pad=(14, 6))
        if full:
            chip(draw, (W / 2, ZOOM_Y + ZOOM_H + 50), f"MASA {table} · DOLU · {clock(state[1])}", RED)
        else:
            chip(draw, (W / 2, ZOOM_Y + ZOOM_H + 50), f"MASA {table} · BOŞ", GREEN)
            before = self.story.periods[(self.story.periods.masa == table)
                                        & (self.story.periods.bitis_sn <= t + 1e-6)
                                        & (self.story.periods.durum == "dolu")]
            lasted = before.sure_sn.iloc[-1] if len(before) else None
            toast(draw, (W / 2, ZOOM_Y + 40), [f"Masa {table} yeni müşteriye hazır"] +
                  ([f"{lasted:.0f} sn dolu kaldı"] if lasted else []), GREEN)

    def queue(self, canvas, scene, t, k, f):
        cam = scene["cam"]
        qs = self.src.areas[cam].get("queue", [])
        pts = [np.vstack(qs)] if qs else [np.array([[0, 0], [1920, 1080]])]
        for tt in np.linspace(scene["t0"], scene["t1"], 6):
            ff = self.src.frame_at(tt)
            pts += [np.array([[r.x1, r.y1], [r.x2, r.y2]]) for r in self.src.rows(ff, cam).itertuples()
                    if self.story.waiting(r.global_id, tt) is not None]
        target = np.vstack(pts)
        img, to, s = self.zoomed(canvas, scene, k, f, (*target.min(0), *target.max(0)))
        rows = self.src.rows(f, cam)
        waiting = [(r, self.story.waiting(r.global_id, t)) for r in rows.itertuples()]
        waiting = [(r, w) for r, w in waiting if w is not None]
        spotlight(img, [(*to(r.x1, r.y1), *to(r.x2, r.y2)) for r, _ in waiting])
        draw = ImageDraw.Draw(img, "RGBA")
        for q in qs:
            polygon(draw, q, to, AMBER, fill=30, width=3)
        for r, w in waiting:
            x1, y1 = to(r.x1, r.y1)
            x2, y2 = to(r.x2, r.y2)
            glow(draw, (x1, y1, x2, y2), AMBER, width=3)
            tag(draw, (x1 + 4, y1 + 6), f"G{r.global_id} {clock(w)}", (10, 15, 30), bg=AMBER + (255,), size=28)
        speed_pill(draw, (PANE_W - 90, 16), (scene["t1"] - scene["t0"]) / scene["dur"])
        place(canvas, img, (PANE_X, ZOOM_Y), edge=AMBER)
        draw = ImageDraw.Draw(canvas, "RGBA")
        pill(draw, (PANE_X + 16, ZOOM_Y + 14), f"CAM {cam}", WHITE, (0, 0, 0, 150), size=22, pad=(14, 6))
        w = self.story.waits
        left = w[(w.bitis_sn <= t) & (t - w.bitis_sn < 2.5 * (scene["t1"] - scene["t0"]) / scene["dur"])
                 & (w.bitis_sn >= scene["t0"])]
        if len(left):
            r = left.iloc[-1]
            toast(draw, (W / 2, ZOOM_Y + 40), [f"G{int(r.global_id)} sıradan çıktı", f"{r.sure_sn:.0f} sn bekledi"],
                  AMBER)
        chip(draw, (W / 2, ZOOM_Y + ZOOM_H + 50), f"Şu an sırada: {len(waiting)} kişi", AMBER, solid=False)
        if len(w):
            caption(draw, ZOOM_Y + ZOOM_H + 150, [("Ortalama bekleme ", MUTED), (f"{w.sure_sn.mean():.0f} sn", WHITE),
                                                  ("  ·  ", MUTED), (f"{w.global_id.nunique()} kişi", WHITE)],
                    size=32)

    def overview(self, canvas, scene, t, k, f):
        def pane(img, to, c):
            draw = ImageDraw.Draw(img, "RGBA")
            for table, poly in self.src.areas[c].get("table", {}).items():
                state = self.story.table(table, t)
                polygon(draw, poly, to, RED if state and state[0] == "dolu" else GREEN, fill=40, width=3)
            boxes(draw, self.src.rows(f, c), to, alpha=170, label=20, width=2)
        self.stacked(canvas, f, pane)
        draw = ImageDraw.Draw(canvas, "RGBA")
        tables = sorted(self.story.tables.masa)
        n_full = 0
        gap, y = 14, 1490
        cw = (W - 80 - gap * (len(tables) - 1)) / len(tables)
        for i, table in enumerate(tables):
            state = self.story.table(table, t)
            full = bool(state) and state[0] == "dolu"
            n_full += full
            x = 40 + i * (cw + gap)
            color = RED if full else GREEN
            draw.rounded_rectangle([x, y, x + cw, y + 70], 35, fill=color + (50 if full else 230,), outline=color,
                                   width=3)
            draw.text((x + cw / 2, y + 35), f"M{table} {'DOLU' if full else 'BOŞ'}", font=font(26, True), fill=WHITE,
                      anchor="mm")
        p, w, m = self.story.periods, self.story.waits, self.story.tables
        empty = p[(p.durum == "boş") & ~p.kesik]
        total = p.groupby("masa").sure_sn.sum().sum()
        cards = [("Doluluk", f"%{100 * p[p.durum == 'dolu'].sure_sn.sum() / total:.0f}"),
                 ("Ort. boş kalma", f"{empty.sure_sn.mean():.0f} sn" if len(empty) else "—"),
                 ("Ort. bekleme", f"{w.sure_sn.mean():.0f} sn" if len(w) else "—"),
                 ("Masa başı", f"{(m.ort_kisi_dolu_iken * m.dolu_sn).sum() / m.dolu_sn.sum():.1f} kişi")]
        cw2, y2 = (W - 80 - 20) / 2, 1590
        for i, (name, value) in enumerate(cards):
            x, yy = 40 + (i % 2) * (cw2 + 20), y2 + (i // 2) * 120
            appear = ease((k - FPS * (.5 + .25 * i)) / (FPS * .4))
            if appear <= 0:
                continue
            draw.rounded_rectangle([x, yy, x + cw2, yy + 104], 22, fill=(255, 255, 255, int(16 * appear)),
                                   outline=(255, 255, 255, int(50 * appear)), width=2)
            draw.text((x + 24, yy + 16), name, font=font(26), fill=MUTED)
            draw.text((x + 24, yy + 50), value, font=font(40, True), fill=WHITE)
        caption(draw, H - 70, [(f"{n_full}/{len(tables)}", RED), (" masa dolu  ·  ", MUTED),
                               (f"{len(self.cams)}", CYAN), (" kamera  ·  ", MUTED), ("tek", CYAN),
                               (" kimlik", MUTED)], size=30)

    def frames(self):
        previous = None
        for scene in SCENES:
            n = int(scene["dur"] * FPS)
            for k in range(n):
                t = scene["t0"] + (scene["t1"] - scene["t0"]) * k / n
                f = self.src.frame_at(t)
                canvas = self.bg.copy()
                header(canvas, scene, k)
                getattr(self, scene["kind"])(canvas, scene, t, k, f)
                out = np.asarray(canvas.convert("RGB"))
                if previous is not None and k < 8:  # sahne geçişi
                    a = (k + 1) / 9
                    out = (out * a + previous * (1 - a)).astype(np.uint8)
                yield out
            previous = out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True, help="tracks.csv ve stats/ bulunan klasör")
    p.add_argument("--seq", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", type=int, nargs="*", help="deneme için yalnız bu sahneler (0'dan)")
    a = p.parse_args()
    if a.only:
        SCENES[:] = [SCENES[i] for i in a.only]
    demo = Demo(a.run, a.seq)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.mp4"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        try:
            if not writer.isOpened():
                raise RuntimeError(f"Video yazıcısı açılamadı: {raw}")
            for frame in demo.frames():
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "h264_mf", "-b:v", "8M",
                        "-pix_fmt", "yuv420p", str(a.out)], check=True)
    print(a.out)


if __name__ == "__main__":
    main()
