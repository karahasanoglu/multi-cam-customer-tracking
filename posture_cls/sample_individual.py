import argparse
import csv
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
from sample_crops import (CAMS, FRAME_NAME, GT_SCALE, INDIVIDUAL, MIN_BOX_H, ZIP_PATH, balanced_pick, crop_window,
                          link_tracks, prelabel, read_gt)

CLASSES = {"Individual": INDIVIDUAL, "Fighting": 5, "Selfie": 6}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(CAMS), default="train")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--classes", nargs="+", choices=list(CLASSES), default=["Individual"])
    parser.add_argument("--out", help="çıktı klasörü adı (varsayılan: <sınıflar>_<split>, örn. individual_train)")
    return parser.parse_args()


def candidates(clips, classes_wanted, rng):
    """Verilen sınıflardaki yürümeyen track'lerden rastgele birer kare."""
    names = {v: k for k, v in CLASSES.items()}
    out = []
    for (cam, clip), frames in clips.items():
        for track in link_tracks(frames):
            classes = [c for _, _, c in track]
            cls = max(set(classes), key=classes.count)
            if cls not in classes_wanted or prelabel(track) is not None:
                continue
            usable = [t for t in track if t[1][3] - t[1][1] >= MIN_BOX_H]
            if usable:
                frame, box, _ = rng.choice(usable)
                out.append({"cam": cam, "clip": clip, "frame": frame, "box": [round(v * GT_SCALE, 1) for v in box],
                            "source": names[cls]})
    return out


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir = HERE / (args.out or f"{'_'.join(c.lower() for c in args.classes)}_{args.split}")
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    zf = zipfile.ZipFile(ZIP_PATH)
    print("GT okunuyor...")
    cands = candidates(read_gt(zf, CAMS[args.split]), {CLASSES[c] for c in args.classes}, rng)
    picked = balanced_pick(cands, args.n, lambda it: (it["cam"], it["source"]), rng)
    rng.shuffle(picked)
    print(f"Aday track: {len(cands)}, seçilen: {len(picked)}")

    fields = ["crop", "cam", "clip", "frame", "x1", "y1", "x2", "y2", "source", "prelabel", "label"]
    with open(out_dir / "samples.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, item in enumerate(picked):
            data = zf.read(FRAME_NAME.format(cam=item["cam"], clip=item["clip"], frame=item["frame"]))
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            box = item["box"]
            x0, y0, x1, y1 = crop_window(box, frame.shape[1], frame.shape[0])
            name = f"cam{item['cam']:02d}_clip{item['clip']}_f{item['frame']}_{i:05d}.jpg"
            cv2.imwrite(str(crops_dir / name), frame[y0:y1, x0:x1])
            writer.writerow({"crop": name, "cam": item["cam"], "clip": item["clip"], "frame": item["frame"],
                             "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "source": item["source"],
                             "prelabel": "", "label": ""})
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(picked)} kırpma kaydedildi")
    print(f"Çıktı: {out_dir}")


if __name__ == "__main__":
    main()
