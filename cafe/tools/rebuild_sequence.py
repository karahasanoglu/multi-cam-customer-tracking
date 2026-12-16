"""Bir sekansın karelerini Cafe_Dataset.zip'ten, kameralar arasında ortak ve olabildiğince sık bir zaman çizelgesiyle
yeniden yazar.

Veri setinde bazı kliplerde kameralar farklı aralıklarla kaydedilmiş (biri 6, öbürü 10 orijinal karede bir). Yalnız iki
kamerada ortak kareler alınırsa adım 30 olur ve video o klipte her karede 1 saniye atlar. Burada her klip için tüm
kameraların kayıtlı olduğu en sık adım (6 ya da 10) seçilir; adımın tam kaydedilmediği kamera en yakın karesini verir
(10 adımda en fazla 2 orijinal kare = 0,07 sn fark).

Klip listesi var olan clip_map.csv'den okunur; yeni sekans için --cams ve --clips (ilk ve son klip, ikisi dahil)
verilir. Yazılanlar: camXX/frames/000001.jpg ... ve clip_map.csv
(frame, clip, orig_frame = zaman çizelgesindeki orijinal kare, camXX = o kameranın kullanılan orijinal karesi).

    python -m cafe.tools.rebuild_sequence --seq D_k03 --zip "C:/.../Cafe_Dataset.zip"
    python -m cafe.tools.rebuild_sequence --seq E_s01 --cams 17 18 19 20 --clips 151 168 --zip "C:/.../Cafe_Dataset.zip"
"""
import argparse
import csv
import re
import shutil
import zipfile
from pathlib import Path

from cafe import config

STEPS = (6, 10)
PREFIX = "Cafe_Dataset/Dataset/cafe"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seq", required=True)
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--cams", type=int, nargs="+", help="yeni sekans: kameralar")
    p.add_argument("--clips", type=int, nargs=2, metavar=("İLK", "SON"), help="yeni sekans: ardışık klip aralığı")
    a = p.parse_args()
    folder = config.DATA_DIR / a.seq
    if a.clips:
        if not a.cams:
            p.error("--clips ile --cams de verilmeli")
        if (folder / "clip_map.csv").exists():
            p.error(f"{a.seq} zaten var; var olan sekans --clips olmadan yeniden yazılır")
        cams = sorted(a.cams)
        for c in cams:
            (folder / f"cam{c:02d}").mkdir(parents=True, exist_ok=True)
        clips = [str(c) for c in range(a.clips[0], a.clips[1] + 1)]
    else:
        cams = sorted(int(d.name[3:]) for d in folder.glob("cam*") if d.is_dir())
        with open(folder / "clip_map.csv", encoding="utf-8") as f:
            clips = list(dict.fromkeys(r["clip"] for r in csv.DictReader(f)))
    with zipfile.ZipFile(a.zip) as z:
        frames = {}
        pattern = re.compile(rf"{PREFIX}/(\d+)/(\d+)/images/frames_(\d+)\.jpg$")
        wanted = {(str(c), clip) for c in cams for clip in clips}
        for name in z.namelist():
            m = pattern.match(name)
            if m and (m[1], m[2]) in wanted:
                frames.setdefault((int(m[1]), m[2]), set()).add(int(m[3]))
        rows, out = [], {c: folder / f"cam{c:02d}" / "frames.new" for c in cams}
        for d in out.values():
            if d.exists():
                shutil.rmtree(d)
            d.mkdir()
        index = 0
        for clip in clips:
            available = [sorted(frames[(c, clip)]) for c in cams]
            step = min(max(f[1] - f[0] for f in available), max(STEPS))
            step = next(s for s in STEPS if s >= step)
            end = min(f[-1] for f in available)
            for t in range(0, end + 1, step):
                index += 1
                used = [min(f, key=lambda v: abs(v - t)) for f in available]
                for c, source in zip(cams, used):
                    data = z.read(f"{PREFIX}/{c}/{clip}/images/frames_{source}.jpg")
                    (out[c] / f"{index:06d}.jpg").write_bytes(data)
                rows.append([index, clip, t, *used])
            print(f"klip {clip}: adım {step}, {len(range(0, end + 1, step))} kare")
    for c in cams:
        old = folder / f"cam{c:02d}" / "frames"
        if old.exists():
            shutil.rmtree(old)
        out[c].rename(old)
    with open(folder / "clip_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "clip", "orig_frame", *(f"cam{c:02d}" for c in cams)])
        w.writerows(rows)
    print(f"{a.seq}: {index} kare")


if __name__ == "__main__":
    main()
