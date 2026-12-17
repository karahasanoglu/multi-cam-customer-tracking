from ultralytics import YOLO

from cafe import config
from cafe.tracking.common import Tracker, counter_standing, detect, run
from cafe.tracking.posture import TrackPosture
from cafe.tracking.reid import ReID


def make_step(device, fps, areas, imgsz, *, with_embeddings=False, models=None):
    pose_model, reid = models if models is not None else (YOLO(str(config.POSE_MODEL)), ReID(device))
    tracker = Tracker(fps)
    posture = TrackPosture(device)

    def step(idx, frame, detections=None, embeddings=None):
        """detections / embeddings: precomputed for this frame (batched over cameras by the caller), else computed."""
        dets, kpts = detections if detections is not None else detect(pose_model, frame, imgsz, device, areas)
        if embeddings is None:
            embeddings = reid(frame, dets)
        boxes, scores, det_idx, ids = tracker(frame, dets, embeddings)
        kpts = kpts[det_idx]
        merges, expired = tracker.relink.merges, tracker.relink.expired
        posture.remap(merges, expired)
        labels, confidence = posture.classify_tracks(idx, ids, boxes, kpts, frame.shape[0])
        standing = counter_standing(areas, boxes, kpts)
        decisions = posture.smooth(idx, ids, labels, confidence, standing)
        result = boxes, ids, scores, kpts, decisions, merges, expired
        return (result, embeddings[det_idx]) if with_embeddings else result

    return step


if __name__ == "__main__":
    run("pose_tracking_lstm", make_step)
