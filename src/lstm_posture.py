"""Sitting / standing per local track: the posture LSTM on the track's last WINDOW frames, then hysteresis."""
import sys
from collections import defaultdict, deque

import numpy as np
import torch

import config

sys.path.insert(0, str(config.ROOT / "posture_lstm"))
from model import FRAME_H, LABELS, WINDOW, Hysteresis, features, load_model


def pose_features(boxes, kpts, height):
    scale = FRAME_H / height
    points = np.array(kpts, dtype=np.float32, copy=True)
    points[..., :2] *= scale
    return features(np.asarray(boxes) * scale, points, np.ones(len(boxes), bool))


class TrackPosture:
    def __init__(self, device):
        self.device = "cuda" if device == 0 else "cpu"
        self.model = load_model(config.POSTURE_LSTM_MODEL, self.device)
        self.smoothers = defaultdict(Hysteresis)
        self.last = {}
        self.history = defaultdict(lambda: deque(maxlen=WINDOW + 1))

    def remap(self, merges, expired):
        """The local tracker joined track old into new, or dropped tracks: their history and smoothing follow."""
        for old, new in merges.items():
            if self.last.get(old, -1) > self.last.get(new, -1):
                self.last[new] = self.last[old]
                self.smoothers[new] = self.smoothers[old]
            history = self.history[new]
            joined = sorted([*history, *self.history.pop(old, ())], key=lambda obs: obs[0])
            history.clear()
            for obs in joined:
                if history and obs[0] - history[-1][0] > WINDOW:
                    history.clear()
                history.append(obs)
        for tid in set(merges) | expired:
            self.smoothers.pop(tid, None)
            self.last.pop(tid, None)
        for tid in expired:
            self.history.pop(tid, None)

    def predict(self, windows):
        x = torch.from_numpy(np.stack(windows)).to(self.device)
        idx, conf = self.model.predict_last(x)
        return idx.cpu().numpy(), conf.cpu().numpy()

    def classify_tracks(self, frame, ids, boxes, kpts, height):
        """(label indices, confidences) for this frame's boxes from each track's recent history."""
        groups = defaultdict(list)
        for i, (tid, box, kp) in enumerate(zip(ids, boxes, kpts)):
            history = self.history[tid]
            if history and frame - history[-1][0] > WINDOW:
                history.clear()
            history.append((frame, box, kp))
            frames, hist_boxes, points = zip(*history)
            x = pose_features(hist_boxes, points, height)
            # The three motion features describe consecutive observations only.
            breaks = np.flatnonzero(np.diff(frames) != 1) + 1
            x[breaks, -4:-1] = 0
            window = x[-WINDOW:]
            groups[len(window)].append((i, window))
        indices = np.empty(len(ids), int)
        confidence = np.empty(len(ids), np.float32)
        for group in groups.values():
            positions, windows = zip(*group)
            indices[list(positions)], confidence[list(positions)] = self.predict(windows)
        return indices, confidence

    def smooth(self, frame, ids, indices, confidence, standing):
        """Hysteresis per track; standing (e.g. at the counter with hidden legs) overrides the model.
        Returns (raw label, confidence, overridden, final label) per box."""
        decisions = []
        for tid, i, conf, force in zip(ids, indices, confidence, standing):
            missing = frame - self.last.get(tid, frame - 1) - 1
            if missing >= WINDOW:
                self.smoothers.pop(tid, None)
            elif missing:
                self.smoothers[tid].run = 0
            raw = LABELS[i]
            override = bool(force and raw != "Standing")
            final = self.smoothers[tid]("Standing" if override else raw, 1.0 if override else conf)
            decisions.append((raw, float(conf), override, final))
            self.last[tid] = frame
        return decisions
