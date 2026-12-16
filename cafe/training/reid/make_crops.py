import argparse
import io
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from cafe import config

CAFE = "Cafe_Dataset/Dataset/cafe"
GT = "Cafe_Dataset/evaluation/gt_tracks.txt"
HELD = set(range(5, 9)) | set(range(13, 17))  # B (test) ve D (dev) mekânları eğitime girmez
SX, SY = 1920 / 1280, 1080 / 720  # gt_tracks.txt 1280x720 ölçeğinde


def parse_args():
    parser = argparse.ArgumentParser(description="Cafe_Dataset.zip'ten ReID eğitimi için kişi kırpıntıları çıkarır")
    parser.add_argument("--zip", required=True)
    parser.add_argument("--out", default=str(config.REID_CROPS))
    parser.add_argument("--clip-step", type=int, default=3, help="ardışık klipler aynı kişileri içerdiği için seyreltilir")
    parser.add_argument("--frames", type=int, default=8, help="klip başına kare")
    parser.add_argument("--min-h", type=int, default=80)
    return parser.parse_args()


def main():
    """Kimlik = kamera + klip + gt_tracks.txt'deki satır sırası (bir klip içinde aynı kişi aynı sırada yazılı).
    Klipler arası kimlik garanti olmadığı için her klip ayrı kimlikler üretir. Yarıda kalırsa kaldığı yerden devam eder."""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as z:
        t0 = time.time()
        gt = defaultdict(lambda: defaultdict(list))
        with z.open(GT) as f:
            for line in f:
                p = line.split()
                cam, clip = int(p[0]), int(p[1])
                if cam in HELD or clip % args.clip_step:
                    continue
                boxes = gt[(cam, clip)][int(p[2])]
                boxes.append((len(boxes) + 1, *map(float, p[3:7])))
        print(f"{len(gt)} klip", flush=True)

        done = sorted({d.name.rsplit("_", 1)[0] for d in out.iterdir()})
        done = set(done[:-1])
        names = set(z.namelist())
        n_crops = 0
        for k, ((cam, clip), frames) in enumerate(sorted(gt.items())):
            if f"c{cam:02d}_{clip:04d}" in done:
                continue
            fs = sorted(frames)
            pick = sorted({fs[i] for i in np.linspace(0, len(fs) - 1, min(args.frames, len(fs))).round().astype(int)})
            for fr in pick:
                path = f"{CAFE}/{cam}/{clip}/images/frames_{fr}.jpg"
                if path not in names:
                    continue
                with Image.open(io.BytesIO(z.read(path))) as raw_im:
                    image = raw_im.convert("RGB")
                for tid, x1, y1, x2, y2 in frames[fr]:
                    if x1 < 0:
                        continue
                    b = (max(0, x1 * SX), max(0, y1 * SY), min(1920, x2 * SX), min(1080, y2 * SY))
                    if b[3] - b[1] < args.min_h or b[2] - b[0] < 20:
                        continue
                    d = out / f"c{cam:02d}_{clip:04d}_{tid:02d}"
                    d.mkdir(exist_ok=True)
                    image.crop(b).resize((128, 256)).save(d / f"{fr:03d}.jpg", quality=90)
                    n_crops += 1
            if k % 200 == 0:
                print(f"{k}/{len(gt)} klip, {n_crops} kırpıntı, {time.time() - t0:.0f}s", flush=True)
        print(f"bitti: {n_crops} kırpıntı, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
