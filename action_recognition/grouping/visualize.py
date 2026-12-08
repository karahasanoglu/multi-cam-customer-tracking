"""Test kliplerinde uçtan uca çıkarımı videoya çizer: kişinin yerel kimliği, grubu, grubun aktivitesi ve iskelet.

Gruplama end_to_end.py ile aynıdır: aynı masada oturanlar bir grup (kimlik M<masa>) ve GroupNet aktivitesini alır; masada
olmayan kişi ayağı kuyruk bölgesindeyse Kuyruk grubunda Queueing, değilse Other'dır. Kutu rengi gruba bağlıdır, yazı
"ID <yerel kimlik> | <grup> <aktivite> <olasılık>". Yerel kimlik, kişinin o kamera-klipteki track numarasıdır. Kliplerin
zip'te bulunan tüm karelerinden 5 fps tek video yazılır (her kişi için orta karesi en yakın pencere).

    python action_recognition/grouping/visualize.py --zip "C:/.../Cafe_Dataset.zip" --cam 5 --clip 24 25 26
"""
import argparse
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import tables
from common import CLASSES, GROUPNET, ROOT, load_groupnet, normalize, sit_probs
from windows import clip_windows

FRAME_NAME = "Cafe_Dataset/Dataset/cafe/{cam}/{clip}/images/frames_{frame}.jpg"
OUT = ROOT.parent / "outputs" / "action_recognition"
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


@torch.no_grad()
def clip_state(data, cam, clip, net, mean, std, zones):
    """Bir klibin çizim için gerekenleri: (pose satırları, x, meta, yer)."""
    name = f"cam{cam:02d}_clip{clip}.npz"
    pose = np.load(data / "pose_5fps" / name)
    m = pose["matched"]
    d = {k: pose[k][m] for k in ("track", "frame", "det_box", "kpts")}
    w = clip_windows(np.load(data / "features" / name), np.load(data / "posture" / name), "val", cam, clip)
    meta = np.array(w["meta"])
    if not len(meta):
        return d, None, meta, None
    x = torch.tensor(normalize(np.array(w["x"], np.float32), mean, std))
    place = tables.assign(meta, sit_probs(net, x), zones, data)
    off = place <= 0
    place[off] = np.where(tables.in_queue_zone(meta, zones, data)[off], QUEUE, OTHER)
    return d, x, meta, place


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--cam", type=int, default=5)
    p.add_argument("--clip", type=int, nargs="+", default=[24])
    p.add_argument("--data", type=Path, default=ROOT / "data")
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
    for clip in a.clip:
        d, x, meta, place = clip_state(a.data, a.cam, clip, net, mean, std, zones)
        if not len(meta):
            continue
        colors = {}
        for f in sorted(set(d["frame"].tolist())):
            name = FRAME_NAME.format(cam=a.cam, clip=clip, frame=f)
            idx = nearest_windows(meta, d, f)
            if name not in present or not idx:
                continue
            img = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
            img = draw(img, d, f, predict(net, x, meta, idx, place), colors)
            cv2.putText(img, f"kamera {a.cam}  klip {clip}  kare {f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        (255, 255, 255), 3)
            writer.write(cv2.resize(img, SIZE))
            n += 1
    writer.release()
    print(f"{n} kare -> {path}")


if __name__ == "__main__":
    main()
