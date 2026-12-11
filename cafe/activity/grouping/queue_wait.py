"""Distinguish a short, continuous crossing from a wait in a queue polygon."""
from collections import defaultdict, deque
from typing import NamedTuple

import cv2
import numpy as np

from cafe import config


SOURCE_STEP = 6
SOURCE_FPS = config.FPS * SOURCE_STEP
MAX_VISIT_SECONDS = 1.25
MIN_CROSSING_SPEED = .55  # Person heights per second.
MIN_CROSSING_DISTANCE = .29
MIN_STRAIGHTNESS = .74  # Net travel divided by path length.
STOP_SPEED = .36
STOP_OBSERVATIONS = 2


class Sample(NamedTuple):
    frame: int
    inside: bool
    continuous: bool
    foot: np.ndarray
    height: float
    speed: float


def _samples(pose, indices, polygons):
    last = None
    speeds = deque(maxlen=2)
    for i in sorted(indices, key=lambda n: pose["frame"][n]):
        if not pose["matched"][i]:
            last = None
            speeds.clear()
            continue
        f = int(pose["frame"][i])
        x1, y1, x2, y2 = pose["det_box"][i]
        foot = np.array([(x1 + x2) / 2, y2])
        height = max(float(y2 - y1), 1.)
        gap = f - last.frame if last is not None else 0
        continuous = 0 < gap <= SOURCE_STEP + 1
        if continuous:
            scale = (last.height + height) / 2
            speeds.append(float(np.linalg.norm(foot - last.foot) * SOURCE_FPS / (scale * gap)))
        else:
            speeds.clear()
        point = tuple(map(float, foot))
        inside = any(cv2.pointPolygonTest(poly, point, False) >= 0 for poly in polygons)
        speed = sum(speeds) / len(speeds) if speeds else float("inf")
        last = Sample(f, inside, continuous, foot, height, speed)
        yield last


def _crossed(visit, previous, outside):
    if (outside.frame - visit[0].frame) / SOURCE_FPS > MAX_VISIT_SECONDS:
        return False
    if previous is None and len(visit) < 3:
        return False
    slow = 0
    for sample in visit:
        slow = slow + 1 if sample.speed <= STOP_SPEED else 0
        if slow >= STOP_OBSERVATIONS:
            return False
    path = [*visit, outside] if previous is None else [previous, *visit, outside]
    height = float(np.median([sample.height for sample in visit]))
    points = np.stack([sample.foot for sample in path])
    net = float(np.linalg.norm(points[-1] - points[0])) / height
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1).sum() / height
    elapsed = (outside.frame - path[0].frame) / SOURCE_FPS
    return (net >= MIN_CROSSING_DISTANCE and net / elapsed >= MIN_CROSSING_SPEED
            and net >= MIN_STRAIGHTNESS * distance)


def waiting_rows(pose, polygons):
    """Keep each non-crossing visit from entry, using its subsequent observations."""
    # NPZ entries are loaded lazily. Materialize each array once per clip.
    pose = {name: pose[name] for name in ("track", "frame", "matched", "det_box")}
    indices_by_track = defaultdict(list)
    for i, track in enumerate(pose["track"]):
        indices_by_track[int(track)].append(i)
    waiting = set()
    for track, indices in indices_by_track.items():
        previous, visit = None, []
        for sample in _samples(pose, indices, polygons):
            if not sample.continuous:
                waiting.update((track, row.frame) for row in visit)
                visit.clear()
                previous = None
            if sample.inside:
                visit.append(sample)
                continue
            if visit and not _crossed(visit, previous, sample):
                waiting.update((track, row.frame) for row in visit)
            visit.clear()
            previous = sample
        waiting.update((track, row.frame) for row in visit)
    return waiting
