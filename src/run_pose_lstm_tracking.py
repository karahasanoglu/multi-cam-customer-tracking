import numpy as np
from ultralytics import YOLO

import config
from common import Tracker, counter_standing, detect, run
from lstm_posture import FramePosture, LABELS
from reid import ReID


def make_step(device, fps, areas, imgsz):
    pose_model = YOLO(str(config.POSE_MODEL))
    reid = ReID(device)
    tracker = Tracker(fps)
    posture = FramePosture(device)

    def step(idx, frame):
        dets, kpts = detect(pose_model, frame, imgsz, device, areas)
        standing = np.asarray(counter_standing(areas, dets[:, :4], kpts), bool)
        labels, confidence = posture.classify(dets[:, :4], kpts, frame.shape[0])
        dets[:, 5] = np.where(standing, LABELS.index("Standing"), labels)
        boxes, scores, det_idx, ids = tracker(frame, dets, reid(frame, dets))
        kpts = kpts[det_idx]
        merges, expired = tracker.relink.merges, tracker.relink.expired
        posture.remap(merges, expired)
        labels, confidence, standing = labels[det_idx], confidence[det_idx], standing[det_idx]
        decisions = posture.smooth(idx, ids, labels, confidence, standing)
        return boxes, ids, scores, kpts, decisions, merges, expired

    return step


if __name__ == "__main__":
    run("pose_lstm_tracking", make_step)
