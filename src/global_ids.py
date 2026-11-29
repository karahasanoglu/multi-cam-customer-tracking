"""Offline cross-camera identities by clustering single-camera tracklets on appearance.

Adapted from regob/vehicle_mtmc (MIT licence), mtmc/mtmc_clustering.py: greedy agglomerative clustering with
average linkage over unit-norm ReID features, best pair first from a max-heap, stopping below `min_sim`.

Differences for synchronised cameras that look at the same room:
- Two tracklets of one camera may share a cluster only if they never overlap in time (fragments of one person).
- Clusters holding different cameras merge only if their cross-camera tracklets are seen together for at least
  `min_overlap` frames: one person in an overlapping room is visible in several cameras at the same moment.
- `must_link` pairs (for example from a calibrated camera pair) start in the same cluster.
- Tracklets of different cameras seen at different shared tables for at least `table_conflict` common frames (and
  more often than at the same table) never merge.
- Two fragments of one camera merge only if the person could have walked the gap: the foot point may move at most
  (0.5 + speed * gap seconds) box heights, the rule of the single-camera Relinker.
- similarity="gallery": tracklet similarity is the mean of the top_k pair similarities between the two galleries of
  sharpest crops instead of the cosine of the mean vectors.
- With max_dist, tracklets of different cameras whose median distance on the approximate floor plan exceeds max_dist
  over at least 5 shared frames never merge."""
import heapq
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Tracklet:
    cam: int
    local_id: int
    frames: np.ndarray     # processed frame numbers where the tracklet is visible
    feature: np.ndarray    # unit-norm mean appearance vector
    tables: dict = field(default_factory=dict)  # frame -> shared table id while seated at a table
    boxes: dict = field(default_factory=dict)   # frame -> (x1, y1, x2, y2), for the walking-speed check
    fps: float = 29.97 / 6
    gallery: object = None                      # (n, d) unit vectors of the best crops, optional
    positions: dict = field(default_factory=dict)  # frame -> (X, Y) metres on the approximate floor plan


def _overlap(a, b):
    return len(np.intersect1d(a.frames, b.frames, assume_unique=True))


def _table_conflict(a, b, limit):
    common = a.tables.keys() & b.tables.keys()
    differ = sum(a.tables[f] != b.tables[f] for f in common)
    return differ >= limit and differ > len(common) - differ


def _reachable(a, b, speed):
    """Same-camera fragments: can the person get from the end of the earlier one to the start of the later one?"""
    first, second = (a, b) if a.frames.max() < b.frames.min() else (b, a)
    end, start = int(first.frames.max()), int(second.frames.min())
    if end not in first.boxes or start not in second.boxes:
        return True
    p, q = np.asarray(first.boxes[end], float), np.asarray(second.boxes[start], float)
    height = max(p[3] - p[1], 1.0)
    moved = np.hypot((p[0] + p[2] - q[0] - q[2]) / 2, p[3] - q[3])
    return moved <= height * (.5 + speed * (start - end) / first.fps)


def _too_far(a, b, max_dist, min_frames=5):
    """Plan coordinates are rough, so the rule only rejects: median distance over shared frames above max_dist."""
    common = sorted(a.positions.keys() & b.positions.keys())
    if max_dist is None or len(common) < min_frames:
        return False
    d = [np.hypot(a.positions[f][0] - b.positions[f][0], a.positions[f][1] - b.positions[f][1]) for f in common]
    return float(np.median(d)) > max_dist


def _compatible(tracklets, left, right, min_overlap, table_conflict=None, speed=4.0, max_dist=None):
    cross = 0
    for i in left:
        for j in right:
            a, b = tracklets[i], tracklets[j]
            n = _overlap(a, b)
            if a.cam == b.cam:
                if n or not _reachable(a, b, speed):
                    return False
            else:
                if table_conflict is not None and _table_conflict(a, b, table_conflict):
                    return False
                if _too_far(a, b, max_dist):
                    return False
                cross += n
    has_cross = any(tracklets[i].cam != tracklets[j].cam for i in left for j in right)
    return not has_cross or cross >= min_overlap


def _similarity(sim, left, right):
    return float(sim[np.ix_(left, right)].mean())


def _pair_similarity(tracklets, similarity, top_k):
    features = np.stack([t.feature for t in tracklets]) if tracklets else np.zeros((0, 1))
    sim = features @ features.T
    if similarity == "gallery":
        for i, a in enumerate(tracklets):
            for j in range(i + 1, len(tracklets)):
                b = tracklets[j]
                if a.gallery is not None and b.gallery is not None and len(a.gallery) and len(b.gallery):
                    pairs = np.sort((np.asarray(a.gallery) @ np.asarray(b.gallery).T).ravel())
                    sim[i, j] = sim[j, i] = float(pairs[-top_k:].mean())
    return sim


def cluster_tracklets(tracklets, must_link, min_sim, min_overlap, table_conflict=5, speed=4.0,
                      similarity="mean", top_k=3, max_dist=None):
    """Returns {(cam, local_id): global id}; ids are numbered by first appearance."""
    index = {(t.cam, t.local_id): k for k, t in enumerate(tracklets)}
    parent = list(range(len(tracklets)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    members = {k: [k] for k in range(len(tracklets))}
    for a, b in must_link:
        if a not in index or b not in index:
            continue
        ra, rb = root(index[a]), root(index[b])
        # A geometric matcher can pass one id between two overlapping tracks of a camera; never join those.
        if ra != rb and _compatible(tracklets, members[ra], members[rb], 0, None, speed):
            parent[ra] = rb
            members[rb] += members.pop(ra)
    clusters = {r: m for r, m in members.items()}

    sim = _pair_similarity(tracklets, similarity, top_k)
    version = {c: 0 for c in clusters}
    heap = []

    def push(c, d):
        s = _similarity(sim, clusters[c], clusters[d])
        if s >= min_sim and _compatible(tracklets, clusters[c], clusters[d], min_overlap, table_conflict, speed,
                                         max_dist):
            heapq.heappush(heap, (-s, c, d, version[c], version[d]))

    keys = sorted(clusters)
    for x, c in enumerate(keys):
        for d in keys[x + 1:]:
            push(c, d)
    while heap:
        _, c, d, vc, vd = heapq.heappop(heap)
        if c not in clusters or d not in clusters or version[c] != vc or version[d] != vd:
            continue
        clusters[c] += clusters.pop(d)
        version.pop(d)
        version[c] += 1
        for e in clusters:
            if e != c:
                push(min(c, e), max(c, e))

    order = sorted(clusters.values(), key=lambda members: min(int(tracklets[k].frames.min()) for k in members))
    return {(tracklets[k].cam, tracklets[k].local_id): gid
            for gid, members in enumerate(order, 1) for k in members}
