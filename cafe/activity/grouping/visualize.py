"""Test kliplerinde uçtan uca çıkarımı videoya çizer: kişinin yerel kimliği, grubu, grubun aktivitesi ve iskelet.

Gruplama end_to_end.py ile aynıdır: aynı masada oturanlar bir grup (kimlik M<masa>) ve GroupNet aktivitesini alır; masada
olmayan kişi kuyruk bölgesinde bekliyorsa Queueing, değilse Other'dır. Kutu rengi gruba bağlıdır, yazı
"ID <yerel kimlik> | <grup> <aktivite> <olasılık>". Yerel kimlik, kişinin track numarasıdır.

Ardışık klipler tek bir dizi olarak işlenir (track_clips.py tracker kimliklerini klipler arasında korur): özellikler,
pencereler ve masa durumu klip sınırında kesilmez. Her kare için kişinin o kareyi ortalayan penceresi kullanılır; track'in
başı ve sonu boş satırla doldurulmuş pencere alır (windows.padded_windows). Masa/kuyruk bölgeleri değişen (farklı görüş
dönemi) klipler ayrı dizilerdir. Kliplerin zip'te bulunan tüm karelerinden 5 fps tek video yazılır.

    python -m cafe.activity.grouping.visualize --zip "C:/.../Cafe_Dataset.zip" --cam 5 --clip 24 25 26
"""
import argparse
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from cafe.activity.grouping import tables
from cafe.activity.grouping.common import CLASSES, GROUPNET, load_groupnet, normalize, sit_probs
from cafe.activity.features.features import clip_features
from cafe.activity.features.windows import padded_windows
from cafe import config

FRAME_NAME = "Cafe_Dataset/Dataset/cafe/{cam}/{clip}/images/frames_{frame}.jpg"
OUT = config.OUT_DIR / "activity"
# masa grubu renkleri (RGB); kuyruk mavisine ve Other grisine benzeyenler yok
COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (245, 130, 48), (145, 30, 180), (240, 50, 230),
          (210, 245, 60), (250, 190, 212), (170, 110, 40), (128, 0, 0)]
QUEUE_COLOR, OTHER_COLOR = (255, 160, 0), (160, 160, 160)
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (0, 5), (0, 6)]
KPT_THR = 0.4
QUEUE, OTHER = -2, -3  # masada olmayan: kuyruk bölgesinde / değil
FPS = 5
SIZE = (1280, 720)


def label(img, text, x, y, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(img, (x, y - h - 8), (x + w + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)


@torch.no_grad()
def predict(net, x, meta, idx, place):
    """Karedeki pencereler (idx) için {track: (grup adı, sınıf, olasılık)}."""
    tables_, out = defaultdict(list), {}
    for i in idx:
        t = int(meta[i, 2])
        if place[i] > 0:
            tables_[int(place[i])].append(i)
        elif place[i] == QUEUE:
            out[t] = ("Kuyruk", "Queueing", 1.0)
        else:
            out[t] = (None, "Other", 1.0)
    if tables_:
        members = list(tables_.values())
        order = [i for m in members for i in m]
        prob = net.group_logits(x[order], torch.tensor([len(m) for m in members])).softmax(1).numpy()
        for no, m, pr in zip(tables_, members, prob):
            for i in m:
                out[int(meta[i, 2])] = (f"M{no}", CLASSES[pr.argmax()], float(pr.max()))
    return out


def draw(img, d, frame, pred, colors):
    for i in np.where(d["frame"] == frame)[0]:
        t = int(d["track"][i])
        if t not in pred:
            continue
        gid, cls, p = pred[t]
        color = colors.setdefault(gid, COLORS[len(colors) % len(COLORS)][::-1]) if gid and gid[0] == "M" else \
            (QUEUE_COLOR if gid == "Kuyruk" else OTHER_COLOR)
        x1, y1, x2, y2 = d["det_box"][i].astype(int)
        kp = d["kpts"][i]
        for a, b in BONES:
            if kp[a, 2] >= KPT_THR and kp[b, 2] >= KPT_THR:
                cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), color, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        text = f"ID {t} | {gid} {cls} {p:.2f}" if gid and gid[0] == "M" else f"ID {t} | {cls}"
        label(img, text, x1, y1, color)
    return img


def nearest_windows(meta, d, frame):
    """Karede görünen her kişi için orta karesi bu kareye en yakın penceresi (pencere indeksleri)."""
    out = []
    for t in set(d["track"][d["frame"] == frame].tolist()):
        w = np.where(meta[:, 2] == t)[0]
        if len(w):
            out.append(int(w[np.argmin(np.abs(meta[w, 3] - frame))]))
    return out


def merge_clips(data, cam, clips):
    """Ardışık kliplerin pose_5fps satırlarını tek diziye çevirir: kare numaraları önceki kliplerin sonuna eklenir.
    Dönüş: (birleşik pose, {klip: (ilk dizi karesi, son dizi karesi)})."""
    parts, span, start = [], {}, 0
    for clip in clips:
        p = np.load(data / "pose_5fps" / f"cam{cam:02d}_clip{clip}.npz")
        part = {k: p[k] for k in ("track", "frame", "det_box", "kpts", "matched")}
        part["frame"] = part["frame"].astype(np.int64) + start
        parts.append(part)
        end = start + int(p["frame"].max())
        span[clip] = (start, end)
        start = end + 6
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}, span


@torch.no_grad()
def sequence_state(data, cam, clips, net, mean, std, zones_of):
    """Bir klip dizisinin çizim için gerekenleri: (pose satırları, klip kare aralıkları, x, meta, yer). meta'daki
    klip dizinin ilk klibidir, kareler dizi karesidir."""
    pose, span = merge_clips(data, cam, clips)
    m = pose["matched"]
    d = {k: pose[k][m] for k in ("track", "frame", "det_box", "kpts")}
    X, M = clip_features(pose)
    n = len(pose["track"])
    x, meta = padded_windows({"X": X, "M": M, "track": pose["track"], "frame": pose["frame"], "matched": m,
                              "cls": np.full(n, -1), "group": np.full(n, -1)}, cam, clips[0])
    if not len(meta):
        return d, span, None, meta, None
    x = torch.tensor(normalize(x, mean, std))
    seq = {(cam, clips[0]): pose}
    place = tables.assign(meta, sit_probs(net, x), zones_of, seq)
    off = place <= 0
    place[off] = np.where(tables.queue_waiting(meta, zones_of, seq)[off], QUEUE, OTHER)
    return d, span, x, meta, place


def same_zone_runs(zones_of, cam, clips):
    """Klipleri aynı masa/kuyruk bölgelerini (aynı görüş dönemi) paylaşan ardışık dizilere böler."""
    runs = []
    for clip in clips:
        if runs and zones_of.get((cam, clip)) is zones_of.get((cam, runs[-1][-1])):
            runs[-1].append(clip)
        else:
            runs.append([clip])
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--cam", type=int, default=5)
    p.add_argument("--clip", type=int, nargs="+", default=[24])
    p.add_argument("--data", type=Path, default=config.ACTIVITY_DATA)
    p.add_argument("--groupnet", type=Path, default=GROUPNET)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    net, mean, std = load_groupnet(a.groupnet)
    zones = tables.load_zones()
    zf = zipfile.ZipFile(a.zip)
    present = set(zf.namelist())
    a.out.mkdir(parents=True, exist_ok=True)
    clips = f"clips{a.clip[0]}-{a.clip[-1]}" if len(a.clip) > 1 else f"clip{a.clip[0]}"
    path = a.out / f"inference_cam{a.cam:02d}_{clips}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    n = 0
    for run in same_zone_runs(zones, a.cam, a.clip):
        d, span, x, meta, place = sequence_state(a.data, a.cam, run, net, mean, std, zones)
        if not len(meta):
            continue
        colors = {}
        for clip in run:
            first, last = span[clip]
            for g in sorted(set(d["frame"][(d["frame"] >= first) & (d["frame"] <= last)].tolist())):
                name = FRAME_NAME.format(cam=a.cam, clip=clip, frame=g - first)
                idx = nearest_windows(meta, d, g)
                if name not in present or not idx:
                    continue
                img = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
                img = draw(img, d, g, predict(net, x, meta, idx, place), colors)
                cv2.putText(img, f"kamera {a.cam}  klip {clip}  kare {g - first}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
                writer.write(cv2.resize(img, SIZE))
                n += 1
    writer.release()
    print(f"{n} kare -> {path}")


if __name__ == "__main__":
    main()
