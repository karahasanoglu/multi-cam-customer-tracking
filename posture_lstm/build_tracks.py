import argparse
import csv
import pickle
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "posture_cls"))
sys.path.insert(0, str(HERE.parent / "src"))
from sample_crops import CAMS, FRAME_NAME, GT_SCALE, ZIP_PATH, iou_matrix, link_tracks, prelabel, read_gt
import config

SAMPLES = {"train": ["individual_train", "fighting_selfie_train"], "eval": ["individual_eval", "fighting_selfie_eval"]}
MIN_TRACK_LEN = 3
MATCH_IOU = 0.5
BATCH = 8


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(SAMPLES), default="train")
    return parser.parse_args()


def manual_labels(split):
    """(cam, clip) -> [(frame, kare ölçeğinde kutu, etiket, ön etiket, sınıf)]. Train'de boş etiket yerine ön etiket
    kullanılır, eval'de sadece elle verilen etiket."""
    out = defaultdict(list)
    for name in SAMPLES[split]:
        rows = csv.DictReader(open(HERE.parent / "posture_cls" / name / "samples.csv", newline="", encoding="utf-8"))
        for r in rows:
            label = r["label"] or (r["prelabel"] if split == "train" else "")
            if label in ("Sitting", "Standing"):
                box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
                out[(int(r["cam"]), int(r["clip"]))].append((int(r["frame"]), box, label, r["prelabel"], r["source"]))
    return out


def find_track(tracks, frame, box):
    best, best_iou = None, 0.9
    for i, t in enumerate(tracks):
        for f, b, _ in t:
            if f == frame:
                v = iou_matrix(np.array([[x * GT_SCALE for x in b]]), np.array([box]))[0, 0]
                if v > best_iou:
                    best, best_iou = i, v
    return best


def labeled_tracks(frames, manual):
    """Bir klipteki etiketli track'ler: elle etiketli Individual/Fighting/Selfie'ler ve aktiviteden etiket alanlar."""
    tracks = link_tracks(frames)
    out = {}
    for frame, box, label, pre, source in manual:
        i = find_track(tracks, frame, box)
        if i is not None:
            out[i] = {"label": label, "source": source, "prelabel": pre, "labeled_frame": frame}
    for i, t in enumerate(tracks):
        if i in out or len(t) < MIN_TRACK_LEN:
            continue
        pre = prelabel(t)
        if pre is not None:
            out[i] = {"label": pre[0], "source": pre[1], "prelabel": "", "labeled_frame": None}
    return [dict(info, frames=[f for f, _, _ in tracks[i]], gt_boxes=np.array([b for _, b, _ in tracks[i]]) * GT_SCALE)
            for i, info in out.items() if len(tracks[i]) >= MIN_TRACK_LEN]


def run_pose(pose, zf, cam, clip, frames):
    """Kare -> (kutular, keypoint'ler)."""
    out = {}
    for s in range(0, len(frames), BATCH):
        chunk = frames[s:s + BATCH]
        imgs = [cv2.imdecode(np.frombuffer(zf.read(FRAME_NAME.format(cam=cam, clip=clip, frame=f)), np.uint8),
                             cv2.IMREAD_COLOR) for f in chunk]
        for f, res in zip(chunk, pose.predict(imgs, conf=config.POSE_CONF, imgsz=config.IMGSZ, device=0, verbose=False)):
            kp = res.keypoints.data.cpu().numpy() if res.keypoints is not None else np.zeros((0, 17, 3))
            out[f] = (res.boxes.xyxy.cpu().numpy(), kp)
    return out


def attach_pose(track, poses):
    """Her karede GT kutusuyla en iyi örtüşen pose tespiti; yoksa matched=False."""
    n = len(track["frames"])
    boxes, kpts = np.zeros((n, 4), np.float32), np.zeros((n, 17, 3), np.float32)
    matched = np.zeros(n, bool)
    for i, (f, gt) in enumerate(zip(track["frames"], track["gt_boxes"])):
        det_boxes, det_kpts = poses[f]
        if len(det_boxes):
            m = iou_matrix(gt[None], det_boxes)[0]
            j = int(np.argmax(m))
            if m[j] >= MATCH_IOU:
                boxes[i], kpts[i], matched[i] = det_boxes[j], det_kpts[j], True
        if not matched[i]:
            boxes[i] = gt
    track.update(boxes=boxes, kpts=kpts, matched=matched)


def main():
    args = parse_args()
    zf = zipfile.ZipFile(ZIP_PATH)
    manual = manual_labels(args.split)
    print(f"Elle etiketli klip: {len(manual)}. GT okunuyor...")
    clips = read_gt(zf, CAMS[args.split])
    pose = YOLO(str(config.POSE_MODEL))

    out, start = [], time.time()
    keys = sorted(manual)
    for n, key in enumerate(keys, 1):
        cam, clip = key
        tracks = labeled_tracks(clips[key], manual[key])
        if not tracks:
            continue
        poses = run_pose(pose, zf, cam, clip, sorted({f for t in tracks for f in t["frames"]}))
        for t in tracks:
            attach_pose(t, poses)
            out.append(dict(t, cam=cam, clip=clip))
        if n % 50 == 0:
            print(f"  {n}/{len(keys)} klip, {len(out)} track, {time.time() - start:.0f} sn")

    path = HERE / "data" / f"{args.split}.pkl"
    path.parent.mkdir(exist_ok=True)
    pickle.dump(out, open(path, "wb"))
    by = defaultdict(int)
    for t in out:
        by[(t["source"], t["label"])] += 1
    for (source, label), c in sorted(by.items()):
        print(f"  {source:10s} {label:8s} {c}")
    print(f"Track: {len(out)}, pose eşleşme oranı: {np.mean(np.concatenate([t['matched'] for t in out])):.3f}")
    print(f"Çıktı: {path}")


if __name__ == "__main__":
    main()
