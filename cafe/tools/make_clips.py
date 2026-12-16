"""Cafe_Dataset.zip'ten bir mekânın kameraları için rastgele, senkron N saniyelik kesitler çıkarır (kamera başına mp4).

Kesit, mekânın bütün kameralarında kaydı olan ardışık kliplerden oluşur (cafe_rt sekanslarındaki gibi ardışık
klipler zamanca peş peşe kabul edilir). Zaman çizelgesi 6 orijinal karede birdir (29,97 / 6 = 5 FPS, config.FPS);
klipte bir kamera 10 karede bir kaydedilmişse en yakın karesi kullanılır (en fazla 4 orijinal kare = 0,13 sn fark).

    python -m cafe.tools.make_clips --zip <Cafe_Dataset.zip> --cams 13 14 15 16 --name D_r --count 1 --seed 0

Yazılanlar: data/clips/<ad><nn>/camXX.mp4 ve clip_map.csv (kare, klip, orijinal kare, kamera başına kullanılan kare).
Aynı adla var olan kesitler korunur: yeni pencereler onlarla örtüşmez, numaralar kaldığı yerden devam eder.
Çıktı klasörü cafe/tools/run_clip.py --input için doğrudan kullanılabilir.
"""
import argparse
import csv
import random
import re
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from cafe import config

PREFIX = "Cafe_Dataset/Dataset/cafe"
STEP = 6
ORIG_FPS = 29.97


def index_frames(z, cams):
    """(cam, clip) -> sıralı orijinal kare numaraları"""
    pattern = re.compile(rf"{PREFIX}/(\d+)/(\d+)/images/frames_(\d+)\.jpg$")
    frames = defaultdict(set)
    for name in z.namelist():
        m = pattern.match(name)
        if m and int(m[1]) in cams:
            frames[(int(m[1]), int(m[2]))].add(int(m[3]))
    return {key: sorted(v) for key, v in frames.items()}


def clip_ticks(frames, cams, clip):
    """Klibin zaman çizelgesi: bütün kameraların kapsadığı aralıkta STEP adımlı orijinal kareler."""
    end = min(frames[(c, clip)][-1] for c in cams)
    return list(range(0, end + 1, STEP))


def windows(frames, cams, seconds):
    """Her başlangıç klibi için, bütün kameralarda kayıtlı ardışık kliplerle seconds'ı dolduran pencere."""
    clips = sorted({clip for (_, clip) in frames})
    full = [clip for clip in clips if all((c, clip) in frames for c in cams)]
    need = round(seconds * ORIG_FPS / STEP)
    result = []
    for i, start in enumerate(full):
        total, chosen = 0, []
        for clip in full[i:]:
            if chosen and clip != chosen[-1] + 1:
                break
            chosen.append(clip)
            total += len(clip_ticks(frames, cams, clip))
            if total >= need:
                result.append(chosen)
                break
    return result, need


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--cams", required=True, type=int, nargs="+")
    p.add_argument("--name", required=True, help="kesit adı öneki, örn. D_r -> D_r01, D_r02")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "clips")
    a = p.parse_args()
    cams = sorted(a.cams)
    rng = random.Random(a.seed)
    with zipfile.ZipFile(a.zip) as z:
        frames = index_frames(z, set(cams))
        candidates, need = windows(frames, cams, a.seconds)
        existing = sorted(d for d in a.out.glob(f"{a.name}[0-9][0-9]") if (d / "clip_map.csv").exists())
        taken = []
        for d in existing:
            with open(d / "clip_map.csv", encoding="utf-8") as f:
                taken.append({int(r["clip"]) for r in csv.DictReader(f)})
        picked = []
        for window in rng.sample(candidates, len(candidates)):
            if all(not set(window) & set(other) for other in [*taken, *picked]):
                picked.append(window)
            if len(picked) == a.count:
                break
        if len(picked) < a.count:
            raise SystemExit(f"Yalnız {len(picked)} örtüşmeyen pencere bulundu (istenen {a.count}).")
        if existing:
            print(f"Var olan kesitler korunuyor: {', '.join(d.name for d in existing)}")
        first = max((int(d.name[len(a.name):]) for d in existing), default=0) + 1
        for n, window in enumerate(sorted(picked), first):
            folder = a.out / f"{a.name}{n:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            writers, rows = {}, []
            with ExitStack() as stack:
                for clip in window:
                    for t in clip_ticks(frames, cams, clip):
                        if len(rows) == need:
                            break
                        used = [min(frames[(c, clip)], key=lambda v: abs(v - t)) for c in cams]
                        for c, source in zip(cams, used):
                            data = np.frombuffer(z.read(f"{PREFIX}/{c}/{clip}/images/frames_{source}.jpg"), np.uint8)
                            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                            if c not in writers:
                                h, w = image.shape[:2]
                                writer = cv2.VideoWriter(str(folder / f"cam{c:02d}.mp4"),
                                                         cv2.VideoWriter_fourcc(*"mp4v"), config.FPS, (w, h))
                                stack.callback(writer.release)
                                if not writer.isOpened():
                                    raise RuntimeError(f"Video yazıcısı açılamadı: {folder / f'cam{c:02d}.mp4'}")
                                writers[c] = writer
                            writers[c].write(image)
                        rows.append([len(rows) + 1, clip, t, *used])
            with open(folder / "clip_map.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", "clip", "orig_frame", *(f"cam{c:02d}" for c in cams)])
                w.writerows(rows)
            print(f"{folder.name}: klipler {window[0]}-{window[-1]}, {len(rows)} kare "
                  f"({len(rows) / config.FPS:.1f} sn) -> {folder}")


if __name__ == "__main__":
    main()
