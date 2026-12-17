"""Shared identities as people tracked on the floor plan (metres), for rigs with camera models.

Every observation is bound to a world track in the frame it appears, so every box carries a global ID. A track has a
position on the floor, a velocity, an appearance gallery and at most one local track per camera. Local tracker IDs are
sticky: a bound local track keeps its world track until the cameras contradict each other for several frames.

An unbound observation is matched against the world tracks that have no box in its camera in this frame:
- a track seen by another camera now: the two views must agree in 3D. Body keypoints seen in both views are
  triangulated; the reprojection error, the shoulder height (for the posture) and width must be plausible, and the
  triangulated position must lie near the track's predicted position. Two seated people must be at the same shared
  table.
- a track not seen elsewhere now (lost or seen by no other camera): the observation's floor position from its own camera
  (feet on the floor, or shoulders at the track's or a posture's shoulder height) must be near the prediction and its
  appearance must resemble the track's gallery.
An observation without an unambiguous candidate starts a new track. Two tracks whose views mostly agree for several
frames are merged unless one camera has shown both in the same frame for a few frames; the global ID of the track seen
in more camera frames survives (on a tie the older one). resolve() maps a
merged ID to its survivor, so a caller that delays its output by a few frames can draw the survivor from the start.

Points (keypoints, feet, boxes) are in each camera's lens-corrected pixels, like the projection matrices."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from cafe.multicam.geometry import (
    box_iou as _iou,
    reprojection_error as _reprojection,
    tables_conflict,
    to_plane as _to_plane,
    triangulate,
    unit_vector as _unit,
)

SETTINGS = dict(
    keypoint_confidence=.3, keypoints=(0, 5, 6, 11, 12),  # nose, shoulders, hips
    triangulation_error=.045,       # median reprojection error, box heights
    triangulation_max_error=.12,    # largest single keypoint error, box heights
    shoulder_height=(.45, 1.9), seated_height_range=(.6, 1.2), standing_height_range=(1.1, 1.9),
    shoulder_width=(.15, .65), height_tolerance=.15,  # metres; a track's shoulder height for the same posture
    seated_shoulder_height=1.0, standing_shoulder_height=1.4,
    prediction_distance=.8,         # metres between a triangulated position and the track's prediction
    feet_distance=.8, shoulder_distance=1.3,  # single-view gates, metres
    lost_similarity=.55, min_similarity=.35,
    triangulated_spread=.2, spread_growth=.5,     # metres; metres per second unseen
    appearance_weight=.3, single_view_appearance_weight=.5, ambiguity_margin=.08,
    conflict_error=.25, verify_frames=20, merge_frames=3,
    together_frames=2,  # frames one camera must show two tracks together before they are never merged
    seated_speed=.7, jump_distance=1.0, jump_conflict_error=.1, jump_similarity_drop=.15, jump_frames=2,
    stand_ratio=1.35, stand_frames=2,  # see WorldTracker._release_stand_ups
    max_age_sec=8.0, gallery_rate=.1, max_speed=2.5,
    queue_clean_iou=.1, queue_exit_frames=3, queue_exit_views=3, queue_exit_timeout_sec=4.0,  # see _queue
    queue_gain=.1, queue_order_bonus=.03,
)
SHOULDERS = (5, 6)
FEET = dict(confidence=.5, bottom_fraction=.18)  # ankles: keypoint confidence, how close to the box bottom


@dataclass
class Observation:
    """One box of one camera in one frame."""
    local_id: int
    box: np.ndarray
    point: np.ndarray | None        # feet on the floor, when both are visible
    shared_table: int | None
    embedding: np.ndarray
    keypoints: np.ndarray | None = None
    posture: str | None = None
    cut: bool = False               # the raw box touches the image border (person partly outside the view)


def observe(tid, box, kp, posture, shared_table, embedding, cut=False):
    """Observation with the feet point: the visible ankles near the box bottom (for a seated person both ankles and,
    above them, both knees). cut: the raw (distorted) box touches the image border."""
    ankle = kp[15:17]
    valid = ((ankle[:, 2] >= FEET["confidence"])
             & (ankle[:, 1] >= box[3] - FEET["bottom_fraction"] * (box[3] - box[1]))
             & (ankle[:, 1] <= box[3]) & (ankle[:, 0] >= box[0]) & (ankle[:, 0] <= box[2]))
    if posture == "Sitting":
        knees = kp[13:15]
        valid &= (knees[:, 2] >= FEET["confidence"]) & (knees[:, 1] < ankle[:, 1])
        if not valid.all():
            valid[:] = False
    point = ankle[valid, :2].mean(axis=0) if valid.any() else None
    return Observation(tid, box, point, shared_table, embedding, kp, posture, bool(cut))


@dataclass
class WorldTrack:
    gid: int
    position: np.ndarray
    velocity: np.ndarray
    last_time: float
    first_seen: int
    gallery: np.ndarray
    frames: int = 1
    spread: float = 1.0               # position uncertainty, metres
    height: float | None = None       # last triangulated shoulder height
    height_posture: str | None = None
    bound: dict = field(default_factory=dict)  # camera -> local id
    visible: dict = field(default_factory=dict)  # camera -> frames with a box of this track
    view_similarity: dict = field(default_factory=dict)  # (camera, local id) -> usual similarity to the gallery
    clean: deque = field(default_factory=lambda: deque(maxlen=10))  # (camera, embedding) alone, outside the queue
    queue: dict | None = None         # queue episode: entry appearance, mates, exit views (WorldTracker._queue)


def _survival_key(track):
    """Merge order: the track seen in more camera frames (the clearer, longer-kept view) survives; on a tie the older
    one."""
    return -sum(len(frames) for frames in track.visible.values()), track.first_seen, track.gid


def _height(o):
    return max(o.box[3] - o.box[1], 1.0)


def _keypoints(o):
    if o.keypoints is None:
        return {}
    kp = np.asarray(o.keypoints)
    out = {}
    for k in SETTINGS["keypoints"]:
        x, y, c = kp[k]
        if c >= SETTINGS["keypoint_confidence"] and o.box[0] <= x <= o.box[2] and o.box[1] <= y <= o.box[3]:
            out[k] = np.array([x, y])
    return out


def agreement(o1, P1, o2, P2):
    """3D agreement of two views: (position xy, shoulder height or None, cost in [0, 1]) when they agree, False when
    they contradict, None when the views share too few keypoints to tell."""
    return agreement_detail(o1, P1, o2, P2)[0]


def agreement_detail(o1, P1, o2, P2):
    """(agreement(), median reprojection error in box heights, triangulated floor xy, shoulder height). The error, xy
    and height are given whatever the verdict when the views share at least two keypoints (nan / None otherwise; an
    error of inf when a point lies behind a camera), so that callers can use the geometry as a continuous measure."""
    k1, k2 = _keypoints(o1), _keypoints(o2)
    common = sorted(k1.keys() & k2.keys())
    points, errors = {}, []
    for k in common:
        X = triangulate(P1, k1[k], P2, k2[k])
        if X is None:
            return False, np.inf, None, None
        errors.append(max(_reprojection(P1, X, k1[k]) / _height(o1), _reprojection(P2, X, k2[k]) / _height(o2)))
        points[k] = X
    return _verdict(o1, o2, points, errors)


def agreement_details(pairs):
    """agreement_detail() for many (o1, P1, o2, P2) pairs at once: the keypoint triangulations of all pairs are solved in
    one batched SVD (the per-pair loop of small SVDs dominated the evidence step). Same results as agreement_detail."""
    cache = {}

    def kps(o):
        k = cache.get(id(o))
        if k is None:
            k = cache[id(o)] = _keypoints(o)
        return k

    rows, spans = [], []
    for o1, P1, o2, P2 in pairs:
        k1, k2 = kps(o1), kps(o2)
        common = sorted(k1.keys() & k2.keys())
        spans.append((len(rows), common))
        rows += [(P1, k1[k], P2, k2[k]) for k in common]
    if rows:
        P1s = np.stack([r[0] for r in rows])
        P2s = np.stack([r[2] for r in rows])
        p1s = np.stack([r[1] for r in rows])
        p2s = np.stack([r[3] for r in rows])
        A = np.stack([p1s[:, :1] * P1s[:, 2] - P1s[:, 0], p1s[:, 1:] * P1s[:, 2] - P1s[:, 1],
                      p2s[:, :1] * P2s[:, 2] - P2s[:, 0], p2s[:, 1:] * P2s[:, 2] - P2s[:, 1]], 1)
        H = np.linalg.svd(A)[2][:, -1]
        degenerate = np.abs(H[:, 3]) < 1e-12
        X = H[:, :3] / np.where(degenerate, 1.0, H[:, 3])[:, None]
        Xh = np.concatenate([X, np.ones((len(X), 1))], 1)
        q1 = np.einsum("nij,nj->ni", P1s, Xh)
        q2 = np.einsum("nij,nj->ni", P2s, Xh)
        bad = degenerate | (q1[:, 2] <= 0) | (q2[:, 2] <= 0)
        e1 = np.linalg.norm(q1[:, :2] / q1[:, 2:] - p1s, axis=1)
        e2 = np.linalg.norm(q2[:, :2] / q2[:, 2:] - p2s, axis=1)
    out = []
    for (o1, P1, o2, P2), (start, common) in zip(pairs, spans):
        n = len(common)
        if n and bad[start:start + n].any():
            out.append((False, np.inf, None, None))
            continue
        errors = list(np.maximum(e1[start:start + n] / _height(o1), e2[start:start + n] / _height(o2))) if n else []
        points = {k: X[start + i] for i, k in enumerate(common)}
        out.append(_verdict(o1, o2, points, errors))
    return out


def _verdict(o1, o2, points, errors):
    """agreement_detail()'s decision from the triangulated keypoints and their errors."""
    if len(points) < 2:
        return None, np.nan, None, None
    error = float(np.median(errors))
    xy = np.mean([X[:2] for X in points.values()], axis=0)
    height = None
    if all(k in points for k in SHOULDERS):
        a, b = points[SHOULDERS[0]], points[SHOULDERS[1]]
        height = float((a[2] + b[2]) / 2)
    if not all(k in points for k in SHOULDERS) and len(points) < 3:
        return None, error, xy, height
    if error > SETTINGS["triangulation_error"] or max(errors) > SETTINGS["triangulation_max_error"]:
        return False, error, xy, height
    if height is not None:
        width = np.linalg.norm(points[SHOULDERS[0]] - points[SHOULDERS[1]])
        postures = {o1.posture, o2.posture}
        low, high = SETTINGS["seated_height_range" if postures == {"Sitting"} else
                             "standing_height_range" if postures == {"Standing"} else "shoulder_height"]
        wlow, whigh = SETTINGS["shoulder_width"]
        if not (low <= height <= high and wlow <= width <= whigh):
            return False, error, xy, height
    return (xy, height, error / SETTINGS["triangulation_error"]), error, xy, height


def single_view(o, P, track=None):
    """(floor position, gate in metres) from one camera: feet on the floor, else the shoulders at the track's measured
    shoulder height for this posture or a typical one."""
    if o.point is not None:
        xy = _to_plane(P, o.point, 0.0)
        if xy is not None:
            return xy, SETTINGS["feet_distance"]
    kp = _keypoints(o)
    if all(k in kp for k in SHOULDERS):
        p = (kp[SHOULDERS[0]] + kp[SHOULDERS[1]]) / 2
        if track is not None and track.height is not None and track.height_posture == o.posture:
            z = track.height
        else:
            z = SETTINGS["seated_shoulder_height" if o.posture == "Sitting" else "standing_shoulder_height"]
        xy = _to_plane(P, p, z)
        if xy is not None:
            return xy, SETTINGS["shoulder_distance"]
    return None, None


class WorldTracker:
    def __init__(self, cameras, projections, fps):
        self.cameras = list(cameras)
        self.P = {c: np.asarray(projections[c], float) for c in self.cameras}
        self.dt = 1.0 / fps
        self.now = 0.0
        self.tracks = {}
        self.next_id = 1
        self.frame = 0
        self.strikes = {}
        self.merge_counts = {}
        self.blocked = {}  # (camera, local id, gid) -> last frame the local track may not rejoin that track
        self.breaks = []
        self.merges = []
        self.suspects = set()
        self.seated_height = {}  # (camera, local id) -> (last seated frame, seated box height)
        self.alias = {}    # merged gid -> surviving gid
        self.relabels = []  # queue corrections: camera, local id, old and new gid, first frame they apply to
        self.entries = 0

    # Local tracker bookkeeping -------------------------------------------------------------------------------------
    def remap(self, cam, merges, expired):
        """The local tracker joined local track old into new: new takes old's world track unless it already has one."""
        for old, new in merges.items():
            track = self._owner(cam, old)
            if track is None:
                continue
            del track.bound[cam]
            if self._owner(cam, new) is None:
                track.bound[cam] = new
        for track in self.tracks.values():
            if track.bound.get(cam) in expired:
                del track.bound[cam]

    def resolve(self, gid):
        while gid in self.alias:
            gid = self.alias[gid]
        return gid

    def _owner(self, cam, tid):
        for track in self.tracks.values():
            if track.bound.get(cam) == tid:
                return track
        return None

    # Scoring --------------------------------------------------------------------------------------------------------
    def _predicted(self, track):
        return track.position + track.velocity * (self.now - track.last_time)

    def _spread(self, track):
        return track.spread + SETTINGS["spread_growth"] * (self.now - track.last_time)

    def _cost(self, cam, o, track, seen):
        """Cost of giving observation o (camera cam) to track; None when impossible. seen: {camera: observation}
        already on the track in this frame."""
        sim = float(o.embedding @ track.gallery)
        if not np.isfinite(sim) or sim < SETTINGS["min_similarity"]:
            return None
        w = SETTINGS["appearance_weight"]
        if seen:
            costs, undetermined = [], False
            for c, q in seen.items():
                if tables_conflict(o, q, require_known=True):
                    return None
                result = agreement(o, self.P[cam], q, self.P[c])
                if result is False:
                    return None
                if result is None:
                    undetermined = True
                    continue
                xy, height, cost = result
                limit = max(SETTINGS["prediction_distance"], self._spread(track))
                if np.linalg.norm(xy - self._predicted(track)) > limit:
                    return None
                if (height is not None and track.height is not None and o.posture == q.posture == track.height_posture
                        and abs(height - track.height) > SETTINGS["height_tolerance"]):
                    return None
                costs.append(cost)
            if costs:
                return (1 - w) * float(np.mean(costs)) + w * (1 - sim)
            if not undetermined:
                return None
        if sim < SETTINGS["lost_similarity"]:
            return None
        xy, gate = single_view(o, self.P[cam], track)
        if xy is None:
            return None
        gate = max(gate, self._spread(track))
        distance = np.linalg.norm(xy - self._predicted(track))
        if distance > gate:
            return None
        w = SETTINGS["single_view_appearance_weight"]  # one view locates a person only roughly
        return (1 - w) * distance / gate + w * (1 - sim)

    # Frame update ---------------------------------------------------------------------------------------------------
    def update(self, groups, time=None, queue=None):
        """time: seconds of this frame in the source; frames may be unevenly spaced (default: frame / fps).
        queue: {camera: local ids standing in the queue area} (see _queue)."""
        self.frame += 1
        self.now = self.frame * self.dt if time is None else float(time)
        groups = {c: list(groups.get(c, [])) for c in self.cameras}
        # 1. Sticky bindings (a bound local track that is not visible now keeps its binding until it expires).
        assigned = {c: {} for c in self.cameras}     # camera -> local id -> track
        seen = {}                                    # gid -> {camera: observation}
        for c in self.cameras:
            for o in groups[c]:
                track = self._owner(c, o.local_id)
                if track is not None:
                    assigned[c][o.local_id] = track
                    seen.setdefault(track.gid, {})[c] = o
        self._verify(seen, assigned)
        # 2. Unbound observations, camera by camera; tracks created here are candidates for the next cameras.
        for c in self.cameras:
            free = [o for o in groups[c] if o.local_id not in assigned[c]]
            if not free:
                continue
            candidates = [t for t in self.tracks.values() if c not in seen.get(t.gid, {})
                          and self.now - t.last_time <= SETTINGS["max_age_sec"]]
            cost = np.full((len(free), len(candidates)), np.inf)
            for r, o in enumerate(free):
                for k, t in enumerate(candidates):
                    if self.blocked.get((c, o.local_id, t.gid), -1) >= self.frame:
                        continue
                    value = self._cost(c, o, t, seen.get(t.gid, {}))
                    if value is not None:
                        cost[r, k] = value
            taken = set()
            for r, k in self._resolve(cost):
                t = candidates[k]
                self._bind(c, free[r].local_id, t)
                assigned[c][free[r].local_id] = t
                seen.setdefault(t.gid, {})[c] = free[r]
                taken.add(r)
            for r, o in enumerate(free):
                if r in taken:
                    continue
                t = self._new_track(c, o)
                assigned[c][o.local_id] = t
                seen[t.gid] = {c: o}
        # 3. State update, merges and expiry.
        for gid, views in seen.items():
            self._update_state(self.tracks[gid], views)
            for cam in views:
                self.tracks[gid].visible.setdefault(cam, set()).add(self.frame)
        self._merge(seen)
        self._queue(seen, groups, queue or {}, self._clean(groups))
        for gid in [g for g, t in self.tracks.items() if self.now - t.last_time > SETTINGS["max_age_sec"]]:
            del self.tracks[gid]
        return {c: [self._owner(c, o.local_id).gid for o in groups[c]] for c in self.cameras}

    def _resolve(self, cost):
        """Hungarian assignment; a row whose best and second-best costs are too close is left out."""
        if not cost.size:
            return []
        valid = np.isfinite(cost)
        for r in range(cost.shape[0]):
            line = np.sort(cost[r][valid[r]])
            if len(line) > 1 and line[1] - line[0] < SETTINGS["ambiguity_margin"]:
                valid[r] = False
        for k in range(cost.shape[1]):
            line = np.sort(cost[:, k][valid[:, k]])
            if len(line) > 1 and line[1] - line[0] < SETTINGS["ambiguity_margin"]:
                valid[:, k] &= cost[:, k] == line[0]
        rows, cols = linear_sum_assignment(np.where(valid, cost, 1e6))
        return [(r, k) for r, k in zip(rows, cols) if valid[r, k]]

    def _bind(self, cam, tid, track):
        old = self._owner(cam, tid)
        if old is not None and old is not track:
            del old.bound[cam]
        track.bound[cam] = tid

    def _new_track(self, cam, o):
        xy, gate = single_view(o, self.P[cam])
        if xy is None:
            xy, gate = np.zeros(2), 100.0
        track = WorldTrack(self.next_id, xy, np.zeros(2), self.now, self.frame,
                           o.embedding / (np.linalg.norm(o.embedding) + 1e-9), spread=gate)
        track.bound[cam] = o.local_id
        self.tracks[track.gid] = track
        self.next_id += 1
        return track

    def _update_state(self, track, views):
        views = {c: o for c, o in views.items() if (track.gid, c) not in self.suspects} or views
        cams = sorted(views)
        measured, weight, spread = None, .3, None
        for i, a in enumerate(cams):
            for b in cams[i + 1:]:
                result = agreement(views[a], self.P[a], views[b], self.P[b])
                if result:
                    measured, height, _ = result
                    weight, spread = .8, SETTINGS["triangulated_spread"]
                    if height is not None and views[a].posture == views[b].posture:
                        track.height, track.height_posture = height, views[a].posture
                    break
            if measured is not None:
                break
        if measured is None:
            estimates = [single_view(views[c], self.P[c], track) for c in cams]
            estimates = [(xy, gate) for xy, gate in estimates if xy is not None]
            if estimates:
                xy, gate = min(estimates, key=lambda e: e[1])
                measured, weight = xy, (.6 if gate == SETTINGS["feet_distance"] else .3)
                spread = gate / 2
        if measured is not None:
            predicted = self._predicted(track)
            elapsed = max(self.now - track.last_time, self.dt)
            if track.frames > 1:
                velocity = (measured - track.position) / elapsed
                speed = np.linalg.norm(velocity)
                if speed > SETTINGS["max_speed"]:
                    velocity *= SETTINGS["max_speed"] / speed
                track.velocity = .8 * track.velocity + .2 * velocity
            track.position = (1 - weight) * predicted + weight * measured
            track.spread = min(self._spread(track), spread) if track.frames > 1 else spread
        mean = np.mean([views[c].embedding for c in cams], axis=0)
        mean = mean / (np.linalg.norm(mean) + 1e-9)
        # In the queue people hide each other: the gallery is kept as it was before.
        rate = 0.0 if track.queue and track.queue["inside"] else SETTINGS["gallery_rate"]
        track.gallery = (1 - rate) * track.gallery + rate * mean
        track.gallery /= np.linalg.norm(track.gallery) + 1e-9
        track.last_time = self.now
        track.frames += 1

    def _break_binding(self, key, track, cam, views, assigned, reason):
        del self.strikes[key]
        o = views.pop(cam)
        del track.bound[cam]
        del assigned[cam][o.local_id]
        self.blocked[(cam, o.local_id, track.gid)] = self.frame + SETTINGS["verify_frames"]
        self.breaks.append(dict(frame=self.frame, camera=cam, local_id=int(o.local_id), gid=int(track.gid),
                                reason=reason))

    def _verify(self, seen, assigned):
        """A view that jumps further on the floor than the track can move is released at once (a local tracker that
        hands a seated person's ID to someone walking past). A track whose views contradict each other in 3D (or sit at
        different tables) for verify_frames frames releases the view that looks least like the track; frames where the
        two views are not both visible neither count nor reset."""
        self._release_jumps(seen, assigned)
        self._release_stand_ups(seen, assigned)
        checked = set()
        for gid, views in list(seen.items()):
            track = self.tracks[gid]
            cams = sorted(views)
            for i, a in enumerate(cams):
                for b in cams[i + 1:]:
                    if a not in views or b not in views:
                        continue
                    oa, ob = views[a], views[b]
                    key = (gid, a, oa.local_id, b, ob.local_id)
                    checked.add(key)
                    if tables_conflict(oa, ob):
                        reason = "masa"
                    elif self._shoulder_error(oa, self.P[a], ob, self.P[b]) > SETTINGS["conflict_error"]:
                        reason = "geometri"
                    else:
                        self.strikes.pop(key, None)
                        continue
                    self.strikes[key] = self.strikes.get(key, 0) + 1
                    if self.strikes[key] < SETTINGS["verify_frames"]:
                        continue
                    cam = min((a, b), key=lambda c: float(views[c].embedding @ track.gallery))
                    self._break_binding(key, track, cam, views, assigned, reason)
        # Pairs that no longer share a track are forgotten.
        def bound(gid, cam, tid):
            return gid in self.tracks and self.tracks[gid].bound.get(cam) == tid
        self.strikes = {k: v for k, v in self.strikes.items()
                        if (bound(*k[1:]) if k[0] in ("jump", "stand")
                            else k in checked or bound(*k[:3]) and bound(k[0], *k[3:]))}

    def _release_jumps(self, seen, assigned):
        """A local tracker that hands someone's ID to a person nearby (typically someone walking past a seated person):
        the view jumps on the floor further than the track can move, looks clearly less like the track than it did a
        moment ago, and another camera still sees the track where it was with the two views no longer agreeing in 3D.
        Such a view is released after jump_frames frames instead of verify_frames."""
        self.suspects = set()  # (gid, camera) views that jumped this frame: they do not move the track
        for gid, views in list(seen.items()):
            track = self.tracks[gid]
            if track.frames < 2 or len(views) < 2:
                continue
            seated = track.height_posture == "Sitting" or all(o.posture == "Sitting" for o in views.values())
            reach = (SETTINGS["seated_speed"] if seated else SETTINGS["max_speed"]) * max(self.now - track.last_time,
                                                                                         self.dt)
            predicted = self._predicted(track)
            jumped = set()
            for cam, o in views.items():
                xy, _ = single_view(o, self.P[cam], track)
                sim = float(o.embedding @ track.gallery)
                usual = track.view_similarity.get((cam, o.local_id), sim)
                if (xy is not None and np.linalg.norm(xy - predicted) > reach + SETTINGS["jump_distance"]
                        and usual - sim > SETTINGS["jump_similarity_drop"]):
                    jumped.add(cam)
                else:
                    track.view_similarity[(cam, o.local_id)] = .8 * usual + .2 * sim
            for cam in sorted(jumped):
                key = ("jump", gid, cam, views[cam].local_id)
                anchors = [c for c in views if c not in jumped]
                if not any(self._shoulder_error(views[cam], self.P[cam], views[c], self.P[c])
                           > SETTINGS["jump_conflict_error"] for c in anchors):
                    self.strikes.pop(key, None)
                    continue
                self.strikes[key] = self.strikes.get(key, 0) + 1
                if self.strikes[key] < SETTINGS["jump_frames"]:
                    self.suspects.add((gid, cam))
                    continue
                self._break_binding(key, track, cam, views, assigned, "sıçrama")
            for cam in set(views) - jumped:
                self.strikes.pop(("jump", gid, cam, views[cam].local_id), None)

    def _release_stand_ups(self, seen, assigned):
        """A local tracker that hands a seated person's ID to someone standing in front of them: the box grows to
        stand_ratio times the view's seated height and the posture turns to standing, while another camera still sees the
        person seated at a table. Released when that holds for stand_frames frames (a person who really stands up is
        seen standing by the other cameras too). The box must stay grown: a seated person leaning or raising an arm
        grows it only for a frame, while the posture may lag."""
        for gid, views in list(seen.items()):
            track = self.tracks[gid]
            for cam, o in list(views.items()):
                key = ("stand", gid, cam, o.local_id)
                seated = self.seated_height.get((cam, o.local_id))  # (last seated frame, seated height)
                anchored = any(c != cam and q.posture == "Sitting" and q.shared_table is not None
                               for c, q in views.items())
                if (o.posture != "Standing" or not anchored or seated is None
                        or _height(o) < SETTINGS["stand_ratio"] * seated[1]):
                    self.strikes.pop(key, None)
                    continue
                if key not in self.strikes and self.frame - seated[0] > 3:
                    continue
                self.strikes[key] = self.strikes.get(key, 0) + 1
                if self.strikes[key] < SETTINGS["stand_frames"]:
                    continue
                self._break_binding(key, track, cam, views, assigned, "kalkış")
        # Seated height of each view: follows the box while seated, except a sudden growth (the box moving to someone
        # standing in front before the posture follows).
        for views in seen.values():
            for cam, o in views.items():
                if o.posture != "Sitting":
                    continue
                k, h = (cam, o.local_id), _height(o)
                last = self.seated_height.get(k)
                base = h if last is None or self.frame - last[0] > 3 else last[1]
                if h < SETTINGS["stand_ratio"] * base:
                    base = .7 * base + .3 * h
                self.seated_height[k] = (self.frame, base)

    def _shoulder_error(self, o1, P1, o2, P2):
        """Median reprojection error (box heights) of the two shoulders triangulated from both views; 0 without both."""
        k1, k2 = _keypoints(o1), _keypoints(o2)
        common = [k for k in SHOULDERS if k in k1 and k in k2]
        if len(common) < 2:
            return 0.0
        errors = []
        for k in common:
            X = triangulate(P1, k1[k], P2, k2[k])
            if X is None:
                return np.inf
            errors.append(max(_reprojection(P1, X, k1[k]) / _height(o1), _reprojection(P2, X, k2[k]) / _height(o2)))
        return float(np.median(errors))

    def _merge(self, seen):
        """Two tracks seen by different cameras now are one person after merge_frames frames in which most of their
        view pairs agree. One noisy pair among several does not veto (with two cameras on each track there are four
        pairs); frames where the views mostly contradict reset, frames without a verdict neither count nor reset."""
        live = {}
        gids = sorted(seen)
        for i, g1 in enumerate(gids):
            for g2 in gids[i + 1:]:
                v1, v2 = seen[g1], seen[g2]
                if v1.keys() & v2.keys():
                    continue
                agree = contradict = 0
                for a, oa in v1.items():
                    for b, ob in v2.items():
                        if tables_conflict(oa, ob):
                            contradict += 1
                            continue
                        result = agreement(oa, self.P[a], ob, self.P[b])
                        if result is False:
                            contradict += 1
                        elif result is not None:
                            agree += 1
                if contradict > agree:
                    continue
                key = (g1, g2)
                live[key] = self.merge_counts.get(key, 0) + (agree > contradict)
        self.merge_counts = live
        for (g1, g2), n in sorted(self.merge_counts.items(), key=lambda kv: -kv[1]):
            if n < SETTINGS["merge_frames"] or g1 not in self.tracks or g2 not in self.tracks:
                continue
            if seen[g1].keys() & seen[g2].keys():
                continue  # an earlier merge in this frame gave one of them a view in the same camera
            t1, t2 = self.tracks[g1], self.tracks[g2]
            if any(len(t1.visible[c] & t2.visible.get(c, set())) >= SETTINGS["together_frames"] for c in t1.visible):
                continue  # one camera showed both together: two people (a single frame may be a wrong binding)
            keep, drop = (t1, t2) if _survival_key(t1) <= _survival_key(t2) else (t2, t1)
            visible = seen.pop(drop.gid)
            seen[keep.gid].update(visible)
            for cam, tid in drop.bound.items():
                # A binding of the surviving track that is not visible now gives way to the visible one.
                if cam not in keep.bound or cam in visible:
                    keep.bound[cam] = tid
            keep.frames += drop.frames
            for cam, frames in drop.visible.items():
                keep.visible.setdefault(cam, set()).update(frames)
            keep.gallery = keep.gallery + drop.gallery
            keep.gallery /= np.linalg.norm(keep.gallery) + 1e-9
            if not keep.clean and drop.clean:
                keep.clean.extend(drop.clean)
            if drop.queue is not None:
                if keep.queue is None:
                    keep.queue = drop.queue
                else:
                    kq, dq = keep.queue, drop.queue
                    kq["mates"] |= dq["mates"]
                    kq["order"] = min(kq["order"], dq["order"])
                    kq["inside"] = kq["inside"] or dq["inside"]
                    if not kq["inside"]:
                        lefts = [v for v in (kq["left"], dq["left"]) if v is not None]
                        times = [v for v in (kq["left_time"], dq["left_time"]) if v is not None]
                        kq["left"] = min(lefts) if lefts else None
                        kq["left_time"] = min(times) if times else None
                    for c, e in dq["entry"].items():
                        kq["entry"].setdefault(c, e)
                    for c, v in dq["exit"].items():
                        kq["exit"].setdefault(c, []).extend(v)
                keep.queue["mates"].discard(keep.gid)
                keep.queue["mates"].discard(drop.gid)
            del self.tracks[drop.gid]
            for other in self.tracks.values():
                if other.queue is not None and drop.gid in other.queue["mates"]:
                    other.queue["mates"].discard(drop.gid)
                    if other.gid != keep.gid:
                        other.queue["mates"].add(keep.gid)
            self.merge_counts.pop((g1, g2), None)
            self.alias[drop.gid] = keep.gid
            self.merges.append(dict(frame=self.frame, kept=int(keep.gid), dropped=int(drop.gid)))

    # Queue ----------------------------------------------------------------------------------------------------------
    def _clean(self, groups):
        """(camera, local id) -> the box overlaps no other box in that camera."""
        clean = {}
        for c in self.cameras:
            boxes = {o.local_id: o.box for o in groups[c]}
            for o in groups[c]:
                clean[(c, o.local_id)] = all(_iou(o.box, b) < SETTINGS["queue_clean_iou"]
                                             for tid, b in boxes.items() if tid != o.local_id)
        return clean

    def _queue(self, seen, groups, queue, clean):
        """People queueing stand close in line and hide each other, so local trackers swap their IDs there. A swap in
        a queue can only be among the people who queued together. Each person's appearance is taken from views where
        they were alone just before entering. Once someone has left the queue and been seen alone again, two people
        who queued together may have their bindings swapped back, camera by camera (see _requeue). A leaver who is
        swapped onto someone still inside stays in the queue episode, so a later swap can still be corrected."""
        inside_now = {gid for gid, views in seen.items()
                      if any(o.local_id in queue.get(c, ()) for c, o in views.items())}
        for gid, views in seen.items():
            track = self.tracks.get(gid)
            if track is None:
                continue
            q = track.queue
            if gid in inside_now:
                if q is None or not q["inside"]:
                    if not track.clean:
                        continue
                    entry = {}
                    for c, e in track.clean:
                        entry.setdefault(c, []).append(e)
                    self.entries += 1
                    track.queue = q = dict(
                        inside=True, out=0, entry={c: _unit(np.mean(v, axis=0)) for c, v in entry.items()},
                        entry_all=_unit(np.mean([e for _, e in track.clean], axis=0)), order=self.entries,
                        mates=set(), exit={}, left=None, left_time=None)
                q["out"] = 0
                q["mates"] |= inside_now - {gid}
                continue
            if q is None:
                for c, o in views.items():
                    if clean[(c, o.local_id)]:
                        track.clean.append((c, _unit(o.embedding)))
                continue
            if q["inside"]:
                q["out"] += 1
                if q["out"] >= SETTINGS["queue_exit_frames"]:
                    q.update(inside=False, left=self.frame - q["out"] + 1, left_time=self.now)
                continue
            for c, o in views.items():
                if clean[(c, o.local_id)]:
                    q["exit"].setdefault(c, []).append(_unit(o.embedding))
        for gid in sorted(self.tracks):
            track = self.tracks.get(gid)
            q = track.queue if track else None
            if not q or q["inside"]:
                continue
            ready = max((len(v) for v in q["exit"].values()), default=0) >= SETTINGS["queue_exit_views"]
            if ready or self.now - q["left_time"] > SETTINGS["queue_exit_timeout_sec"]:
                self._requeue(gid, seen)
                if any(o.local_id in queue.get(c, ()) for c, o in seen.get(gid, {}).items()):
                    q.update(inside=True, out=0, exit={}, left=None, left_time=None)
                    continue
                track.queue = None
                track.clean.clear()

    def _requeue(self, gid, seen):
        """Swaps of one leaver and the people who queued with them (see _queue), camera by camera. Evidence comes only
        from people who have left the queue and were seen alone since (their exit views): inside the queue people hide
        each other and their present appearance says little. A swap exchanges the bindings of two people only: the
        leaver must look clearly more like the other one's entry appearance than like their own (queue_gain); when the
        other one has left too, their exit views must not prefer their own entry. Two people are compared with entry
        appearances from the same camera, or both with their all-camera averages (ReID scores differ between cameras).
        A swap also exchanges the two people's exit views in that camera: they were taken from the local tracks, which
        now belong to the other person, and left behind they would swap the pair back at the other one's turn. Larger
        permutations are never made: with several similar people one wrong match would move many identities at
        once."""
        members = [gid] + sorted(m for m in self.tracks[gid].queue["mates"]
                                 if m in self.tracks and self.tracks[m].queue is not None)
        exited = sorted((self.tracks[m].queue["left"], m) for m in members if not self.tracks[m].queue["inside"])
        exit_rank = {m: i for i, (_, m) in enumerate(exited)}
        entry_rank = {m: i for i, m in enumerate(sorted((m for _, m in exited),
                                                        key=lambda m: self.tracks[m].queue["order"]))}

        def entries(a, b, c):
            qa, qb = self.tracks[a].queue, self.tracks[b].queue
            if c in qa["entry"] and c in qb["entry"]:
                return qa["entry"][c], qb["entry"][c]
            return qa["entry_all"], qb["entry_all"]

        def bonus(a, b):  # first in, first out
            same = a in exit_rank and b in entry_rank and exit_rank[a] == entry_rank[b]
            return SETTINGS["queue_order_bonus"] if same else 0.0

        for c in self.cameras:
            group = [m for m in members if c in seen.get(m, {})]
            if len(group) < 2:
                continue
            exit_views = {m: _unit(np.mean(self.tracks[m].queue["exit"][c], axis=0)) for m in group
                          if self.tracks[m].queue["exit"].get(c)}
            swaps = []
            for m, now in exit_views.items():
                for n in group:
                    if n == m:
                        continue
                    em, en = entries(m, n, c)
                    gain = float(now @ en) + bonus(m, n) - float(now @ em) - bonus(m, m)
                    if gain < SETTINGS["queue_gain"]:
                        continue
                    if n in exit_views:
                        other = exit_views[n]
                        back = float(other @ em) + bonus(n, m) - float(other @ en) - bonus(n, n)
                        if back < 0:
                            continue
                        gain += back
                    swaps.append((gain, m, n))
            done = set()
            for _, m, n in sorted(swaps, reverse=True):
                if m in done or n in done:
                    continue
                done |= {m, n}
                since = min(self.tracks[k].queue["left"] or self.frame for k in (m, n))
                om, on = seen[m][c], seen[n][c]
                for old, new, o in ((m, n, om), (n, m, on)):
                    self.tracks[new].bound[c] = o.local_id
                    self.relabels.append(dict(frame=self.frame, since=since, camera=c, local_id=int(o.local_id),
                                              old=int(old), new=int(new)))
                    self.breaks.append(dict(frame=self.frame, camera=c, local_id=int(o.local_id), gid=int(old),
                                            reason="sıra", new_gid=int(new)))
                seen[n][c], seen[m][c] = om, on
                qm, qn = self.tracks[m].queue, self.tracks[n].queue
                xm, xn = qm["exit"].pop(c, None), qn["exit"].pop(c, None)
                if xn:
                    qm["exit"][c] = xn
                if xm:
                    qn["exit"][c] = xm


