"""Ardışık klipleri ana kodun tracker'ıyla (YOLO pose + OSNet + Deep OC-SORT + Relinker, src/common.py) izler ve
GT'siz pose_5fps biçiminde yazar; kimlik tracker ID'sidir. Tracker durumu klipler arasında taşınır, böylece ID'ler
klip sınırında korunur. Boşluklar resample.py'deki gibi en çok MAX_GAP kare enterpole edilir. GT olmadığı için cls,
grup ve posture etiketi -1'dir; gt_box = det_box.

    python action_recognition/prep/track_clips.py --zip "C:/.../Cafe_Dataset.zip" --cam 5 --clip 24 25 26
    python action_recognition/features/features.py --data action_recognition/data/tracked
"""
import argparse
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "src"))
sys.path.insert(0, str(ROOT.parent / "posture_lstm"))
import config  # noqa: E402
from build_tracks import FRAME_NAME  # noqa: E402
from common import Tracker, detect  # noqa: E402
from reid import ReID  # noqa: E402
from resample import resample_clip  # noqa: E402


def frames_of(names, cam, clip):
    prefix = FRAME_NAME.format(cam=cam, clip=clip, frame="")[:-4]
    return sorted(int(n[len(prefix):-4]) for n in names if n.startswith(prefix) and n.endswith(".jpg"))


def track_clip(zf, names, cam, clip, pose_model, reid, tracker, device):
    rows = defaultdict(list)
    for f in frames_of(names, cam, clip):
        frame = cv2.imdecode(np.frombuffer(zf.read(FRAME_NAME.format(cam=cam, clip=clip, frame=f)), np.uint8),
                             cv2.IMREAD_COLOR)
        dets, kpts = detect(pose_model, frame, config.IMGSZ, device, {})
        boxes, _, det_idx, ids = tracker(frame, dets, reid(frame, dets))
        for box, d, tid in zip(boxes, det_idx, ids):
            rows["track"].append(tid)
            rows["frame"].append(f)
            rows["det_box"].append(box)
            rows["kpts"].append(kpts[d])
    n = len(rows["track"])
    box = np.asarray(rows["det_box"], np.float32).reshape(-1, 4)
    return {"track": np.asarray(rows["track"], np.int16), "frame": np.asarray(rows["frame"], np.int16),
            "gt_box": box, "det_box": box, "kpts": np.asarray(rows["kpts"], np.float32).reshape(-1, 17, 3),
            "matched": np.ones(n, bool), "cls": np.full(n, -1, np.int8), "group": np.full(n, -1, np.int8)}


class Rows(dict):
    files = property(lambda self: list(self))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--cam", type=int, required=True)
    p.add_argument("--clip", type=int, nargs="+", required=True, help="ardışık klipler, sırayla")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "tracked")
    a = p.parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    pose_model, reid, tracker = YOLO(str(config.POSE_MODEL)), ReID(device), Tracker(config.FPS)
    zf = zipfile.ZipFile(a.zip)
    names = zf.namelist()
    for sub in ("pose_5fps", "posture"):
        (a.data / sub).mkdir(parents=True, exist_ok=True)
    for clip in a.clip:
        raw = track_clip(zf, names, a.cam, clip, pose_model, reid, tracker, device)
        if not len(raw["track"]):
            print(f"cam{a.cam:02d} clip{clip}: tespit yok")
            continue
        r = resample_clip(Rows(raw))
        name = f"cam{a.cam:02d}_clip{clip}.npz"
        np.savez_compressed(a.data / "pose_5fps" / name, **r)
        n = len(r["track"])
        np.savez_compressed(a.data / "posture" / name, label=np.full(n, -1, np.int8), source=np.zeros(n, np.int8))
        print(f"cam{a.cam:02d} clip{clip}: {len(np.unique(r['track']))} track, {n} satır")


if __name__ == "__main__":
    main()
