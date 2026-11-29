import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from sample_crops import box_in_crop

HERE = Path(__file__).parent
KEYS = {ord("s"): "Sitting", ord("a"): "Standing", ord("x"): "Unclear"}
ACCEPT_KEYS = {13, 32}  # Enter, boşluk
COLORS = {"Sitting": (255, 160, 0), "Standing": (0, 200, 0), "": (160, 160, 160)}
BOX_COLOR = (0, 255, 255)
VIEW_H = 640


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="individual_train")
    parser.add_argument("--no-prelabel", action="store_true", help="sadece ön etiketi olmayan kırpmaları göster")
    return parser.parse_args()


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def render(row, crops_dir, idx, total, done):
    crop = cv2.imread(str(crops_dir / row["crop"]))
    ratio = VIEW_H / crop.shape[0]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * ratio)), VIEW_H))
    x1, y1, x2, y2 = [int(v * ratio) for v in box_in_crop(row)]
    cv2.rectangle(crop, (x1, y1), (x2, y2), BOX_COLOR, 2)
    panel = np.full((VIEW_H, 460, 3), 30, dtype=np.uint8)
    color = COLORS[row["prelabel"]]
    lines = [
        (f"{done}/{total} etiketlendi", (200, 200, 200), 0.6),
        (f"cam{int(row['cam']):02d} clip{row['clip']} f{row['frame']}", (200, 200, 200), 0.6),
        (f"kaynak: {row['source']}", (200, 200, 200), 0.6),
        (f"on etiket: {row['prelabel'] or 'yok'}", color, 0.9),
        ("sari kutu = etiketlenen kisi", BOX_COLOR, 0.55),
        ("Enter/bosluk = on etiketi onayla", (255, 255, 255) if row["prelabel"] else (90, 90, 90), 0.55),
        ("s = Sitting", COLORS["Sitting"], 0.55),
        ("a = Standing", COLORS["Standing"], 0.55),
        ("x = belirsiz (kullanilmaz)", (160, 160, 160), 0.55),
        ("b = geri al   q = cik", (255, 255, 255), 0.55),
    ]
    y = 40
    for text, col, scale in lines:
        if text:
            cv2.putText(panel, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2)
        y += 45
    cv2.rectangle(crop, (0, 0), (crop.shape[1] - 1, crop.shape[0] - 1), color, 6)
    return cv2.hconcat([crop, panel])


def next_unlabeled(rows, shown):
    return next((i for i in shown if not rows[i]["label"]), None)


def main():
    args = parse_args()
    split_dir = HERE / args.split
    samples_csv = split_dir / "samples.csv"
    rows = load(samples_csv)
    history = []
    shown = [i for i, r in enumerate(rows) if not (args.no_prelabel and r["prelabel"])]
    idx = next_unlabeled(rows, shown)

    while idx is not None:
        done = sum(1 for i in shown if rows[i]["label"])
        cv2.imshow("review", render(rows[idx], split_dir / "crops", idx, len(shown), done))
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            if history:
                idx = history.pop()
                rows[idx]["label"] = ""
                save(samples_csv, rows)
            continue
        if key in ACCEPT_KEYS and rows[idx]["prelabel"]:
            rows[idx]["label"] = rows[idx]["prelabel"]
        elif key in KEYS:
            rows[idx]["label"] = KEYS[key]
        else:
            continue
        save(samples_csv, rows)
        history.append(idx)
        idx = next_unlabeled(rows, shown)

    cv2.destroyAllWindows()
    labeled = [r for r in rows if r["label"]]
    changed = sum(1 for r in labeled if r["prelabel"] and r["label"] != r["prelabel"])
    print(f"Etiketlenen: {len(labeled)}/{len(rows)}, ön etiketten farklı: {changed}")


if __name__ == "__main__":
    main()
