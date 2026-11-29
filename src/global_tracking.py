from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from pair_calibration import project
from zones import box_poly

SETTINGS = dict(similarity=.75, table_similarity=.85, max_distance_heights=.5,
                ambiguity_margin=.05, confirmation_frames=3, ankle_confidence=.5, ankle_bottom_fraction=.18,
                merge_confirmation_frames=6,
                seated_similarity=.43, upper_body_confidence=.55, upper_body_min_matches=2,
                upper_body_median_error=.055, upper_body_max_error=.10, seated_geometry_weight=.7,
                seated_plane_median_epipolar_error=.09, seated_plane_max_epipolar_error=.16,
                seated_plane_shoulder_confidence=.5, seated_plane_max_error=.35,
                seated_plane_weight=.6, seated_plane_appearance_weight=.18,
                verify_frames=5, verify_ground_factor=2.0, gallery_rate=.1, release_margin=.05)

UPPER_BODY_KEYPOINTS = 7  # COCO nose, eyes, ears and shoulders.
SHOULDER_START = 5


@dataclass
class Observation:
    local_id: int
    box: np.ndarray
    point: object
    shared_table: object
    embedding: np.ndarray
    inside: bool
    keypoints: np.ndarray | None = None
    posture: str | None = None


def observe(tid, box, kp, posture, shared_table, embedding, hull, matrix):
    # Reject truncated legs; for a seated subject also require both lower legs to be visible.
    ankle = kp[15:17]
    valid = ((ankle[:, 2] >= SETTINGS["ankle_confidence"])
             & (ankle[:, 1] >= box[3] - SETTINGS["ankle_bottom_fraction"] * (box[3] - box[1]))
             & (ankle[:, 1] <= box[3]) & (ankle[:, 0] >= box[0]) & (ankle[:, 0] <= box[2]))
    if posture == "Sitting":
        knees = kp[13:15]
        valid &= (knees[:, 2] >= SETTINGS["ankle_confidence"]) & (knees[:, 1] < ankle[:, 1])
        if not valid.all():
            valid[:] = False
    point = ankle[valid, :2].mean(axis=0) if valid.any() else None
    if point is not None:
        inside = cv2.pointPolygonTest(hull, tuple(map(float, point)), False) >= 0
        if inside:
            point = project(matrix, point)
    else:
        # With hidden feet, require an explicitly shared table AND an image box reaching the calibrated area.
        inside = shared_table is not None and cv2.intersectConvexConvex(box_poly(box), hull)[0] > 0
    return Observation(tid, box, point, shared_table, embedding, inside, kp, posture)


def upper_body_error(a, b, fundamental, max_error):
    if a.keypoints is None or b.keypoints is None:
        return None
    heights = np.array([o.box[3] - o.box[1] for o in (a, b)])
    if not np.isfinite(heights).all() or np.any(heights <= 0):
        return None

    upper_body = [np.asarray(o.keypoints)[:UPPER_BODY_KEYPOINTS] for o in (a, b)]
    if any(points.shape != (UPPER_BODY_KEYPOINTS, 3) for points in upper_body):
        return None
    reliable = np.ones(UPPER_BODY_KEYPOINTS, dtype=bool)
    for o, points in zip((a, b), upper_body):
        reliable &= np.isfinite(points).all(axis=1) & (points[:, 2] >= SETTINGS["upper_body_confidence"])
        reliable &= ((points[:, 0] >= o.box[0]) & (points[:, 0] <= o.box[2])
                     & (points[:, 1] >= o.box[1]) & (points[:, 1] <= o.box[3]))
    if reliable.sum() < SETTINGS["upper_body_min_matches"] or not reliable[SHOULDER_START:].any():
        return None

    ref, src = [np.column_stack((points[reliable, :2], np.ones(reliable.sum()))) for points in upper_body]
    # F maps a reference-image point to a line in the second camera at full input resolution.
    ref_lines, src_lines = src @ fundamental, ref @ fundamental.T
    residuals = np.abs(np.sum(src * src_lines, axis=1))
    denominators = np.stack([height * np.linalg.norm(lines[:, :2], axis=1)
                             for height, lines in zip(heights, (ref_lines, src_lines))])
    if not np.isfinite(denominators).all() or np.any(denominators <= 0):
        return None
    errors = np.max(residuals / denominators, axis=0)
    if not np.isfinite(errors).all() or errors.max() > max_error:
        return None
    return float(np.median(errors))


def shoulder_plane_error(a, b, seated_matrix):
    shoulders = [np.asarray(o.keypoints)[SHOULDER_START:UPPER_BODY_KEYPOINTS] for o in (a, b)]
    if any(not np.isfinite(kp).all() or np.any(kp[:, 2] < SETTINGS["seated_plane_shoulder_confidence"])
           for kp in shoulders):
        return None
    ref, src = [kp[:, :2].mean(axis=0) for kp in shoulders]
    try:
        expected = project(seated_matrix, ref)
    except ValueError:
        return None
    return np.linalg.norm(expected - src) / (b.box[3] - b.box[1])


def seated_pair_score(a, b, fundamental, seated_matrix):
    # A shared table gates this path even when the body falls outside the ground calibration hull.
    if a.shared_table is None or a.shared_table != b.shared_table:
        return None
    sim = float(a.embedding @ b.embedding)
    if not np.isfinite(sim) or sim < SETTINGS["seated_similarity"]:
        return None
    if seated_matrix is None:
        cap = SETTINGS["upper_body_median_error"]
        max_error = SETTINGS["upper_body_max_error"]
    else:
        cap = SETTINGS["seated_plane_median_epipolar_error"]
        max_error = SETTINGS["seated_plane_max_epipolar_error"]
    error = upper_body_error(a, b, fundamental, max_error)
    if error is None or error > cap:
        return None
    epipolar_score = 1 - error / cap
    if seated_matrix is None:
        weight = SETTINGS["seated_geometry_weight"]
        return weight * epipolar_score + (1 - weight) * sim

    # An epipolar line can pass through multiple seats. The approximate shoulder plane
    # also constrains where along that line the seated person should be visible.
    offset = shoulder_plane_error(a, b, seated_matrix)
    plane_cap = SETTINGS["seated_plane_max_error"]
    if offset is None or offset > plane_cap:
        return None
    plane_weight = SETTINGS["seated_plane_weight"]
    appearance_weight = SETTINGS["seated_plane_appearance_weight"]
    return (plane_weight * (1 - offset / plane_cap) + appearance_weight * sim
            + (1 - plane_weight - appearance_weight) * epipolar_score)


def appearance_pair_score(a, b):
    """Pairs without geometry (a camera that could not be calibrated): appearance alone, with the strict threshold."""
    sim = float(a.embedding @ b.embedding)
    return sim if np.isfinite(sim) and sim >= SETTINGS["table_similarity"] else None


def pair_score(a, b, fundamental=None, seated_matrix=None):
    if fundamental is not None and (a.point is None or b.point is None or "Sitting" in (a.posture, b.posture)):
        return seated_pair_score(a, b, fundamental, seated_matrix)
    if not (a.inside and b.inside):
        return None
    sim = float(a.embedding @ b.embedding)
    if sim < SETTINGS["similarity"]:
        return None
    if a.point is not None and b.point is not None:
        max_dist = SETTINGS["max_distance_heights"] * (a.box[3] - a.box[1])
        distance = np.linalg.norm(a.point - b.point)
        if max_dist <= 0 or distance > max_dist:
            return None
        return .5 * (sim + 1 - distance / max_dist)
    if a.shared_table is not None and a.shared_table == b.shared_table and sim >= SETTINGS["table_similarity"]:
        return sim
    return None




def resolve(scores):
    """Assignable (row, column) pairs: an ambiguous best candidate on either side is rejected, never its runner-up."""
    valid = np.isfinite(scores)
    for axis in (0, 1):
        for k, line in enumerate(scores if axis == 0 else scores.T):
            ranked = np.sort(line[np.isfinite(line)])
            if not len(ranked):
                continue
            clear = len(ranked) == 1 or ranked[-1] - ranked[-2] >= SETTINGS["ambiguity_margin"]
            mask = (line == ranked[-1]) & clear
            if axis == 0:
                valid[k] &= mask
            else:
                valid[:, k] &= mask
    return [(i, j) for i, j in zip(*linear_sum_assignment(np.where(valid, -scores, 10.0))) if valid[i, j]]


class MultiCamTracker:
    """Shared identities over any number of cameras from per-pair candidates (rig.PairGeometry per (i, j), i < j)."""

    def __init__(self, cameras, pairs):
        self.cameras = list(cameras)
        self.pairs = dict(sorted((tuple(k), v) for k, v in pairs.items()))
        self.bindings = {c: {} for c in self.cameras}
        self.pending = {}
        self.next_id = 1
        # Bound pairs are re-checked every frame: a local tracker that jumps to another person must not carry the G.
        self.frame = 0
        self.strikes = {}      # (i, local i, j, local j) -> consecutive frames with contradicting geometry
        self.gallery = {}      # G -> running mean appearance while its pairs agree
        self.blocked = {}      # (camera, local id, G) -> last frame the track may not rejoin that G
        self.breaks = []       # released bindings, for the run report

    def remap(self, cam, merges, expired):
        mapping = self.bindings[cam]
        for old, new in merges.items():
            old_gid = mapping.pop(old, None)
            if old_gid is not None:
                mapping.setdefault(new, old_gid)
        for tid in expired:
            mapping.pop(tid, None)

    def _active(self, present):
        return {c: {self.bindings[c][t] for t in present[c] if t in self.bindings[c]} for c in self.cameras}

    def _scores(self, pair, left, right, active):
        i, j = pair
        geometry = self.pairs[pair]
        scores = np.full((len(left), len(right)), -np.inf)
        for r, a in enumerate(left):
            ga = self.bindings[i].get(a.local_id)
            for c, b in enumerate(right):
                gb = self.bindings[j].get(b.local_id)
                if ((ga is not None and ga == gb) or (ga is not None and ga in active[j])
                        or (gb is not None and gb in active[i])):
                    continue
                if b.point is not None and b.inside and geometry.ground is not None:
                    # Ground distance is judged in the first camera of the pair, with its box height.
                    try:
                        b = replace(b, point=project(geometry.ground, b.point))
                    except ValueError:
                        continue
                if geometry.ground is None:
                    score = appearance_pair_score(a, b)
                else:
                    score = pair_score(a, b, geometry.fundamental, geometry.seated_matrix)
                if score is not None:
                    scores[r, c] = score
        return scores

    def _evidence(self, pair, a, b):
        """("ok" | "conflict" | None, reason) for two currently visible observations that share a G."""
        geometry = self.pairs[pair]
        verdicts = []
        if geometry.ground is not None and a.point is not None and b.point is not None and a.inside and b.inside:
            try:
                limit = SETTINGS["max_distance_heights"] * (a.box[3] - a.box[1])
                distance = np.linalg.norm(a.point - project(geometry.ground, b.point))
                if distance <= limit:
                    verdicts.append(("ok", "zemin"))
                elif distance > SETTINGS["verify_ground_factor"] * limit:
                    verdicts.append(("conflict", "zemin"))
            except ValueError:
                pass
        # The seated-shoulder plane only describes seated people and is approximate (shoulder height varies, people
        # lean): it can confirm a link but never breaks one on its own.
        if geometry.seated_matrix is not None and a.posture == b.posture == "Sitting":
            offset = shoulder_plane_error(a, b, geometry.seated_matrix)
            if offset is not None and offset <= SETTINGS["seated_plane_max_error"]:
                verdicts.append(("ok", "omuz"))
        if a.shared_table is not None and b.shared_table is not None:
            verdicts.append(("ok" if a.shared_table == b.shared_table else "conflict", "masa"))
        for kind in ("conflict", "ok"):
            for verdict, reason in verdicts:
                if verdict == kind:
                    return verdict, reason
        return None, None

    def _learn(self, gid, *observations):
        mean = np.mean([o.embedding for o in observations], axis=0)
        mean = mean / (np.linalg.norm(mean) + 1e-9)
        old = self.gallery.get(gid)
        rate = SETTINGS["gallery_rate"]
        self.gallery[gid] = mean if old is None else (1 - rate) * old + rate * mean

    def _release(self, gid, sides, visible, reason):
        """Unbind the side that no longer belongs to G: the one contradicting most other holders, then the one that
        looks least like G's appearance."""
        def evidence_count(cam, tid, same_gid, verdict):
            count = 0
            for other_cam, by_id in visible.items():
                pair = (min(cam, other_cam), max(cam, other_cam))
                if other_cam == cam or pair not in self.pairs:
                    continue
                for t, o in by_id.items():
                    held = self.bindings[other_cam].get(t)
                    if held is not None and (held == gid) == same_gid:
                        a, b = (visible[cam][tid], o) if cam < other_cam else (o, visible[cam][tid])
                        count += self._evidence(pair, a, b)[0] == verdict
            return count

        gallery = self.gallery.get(gid)

        def similarity(side):
            return float(visible[side[0]][side[1]].embedding @ gallery) if gallery is not None else 0.0

        # Most contradictions with G's other holders first; then the side that looks clearly less like G (the track
        # that jumped onto someone else); when appearance does not decide, the side that now agrees with another G.
        def key(side):
            return evidence_count(*side, True, "conflict")

        top = max(key(side) for side in sides)
        sides = [side for side in sides if key(side) == top]
        sims = [similarity(side) for side in sides]
        if len(sides) > 1 and abs(sims[0] - sims[1]) > SETTINGS["release_margin"]:
            cam, tid = sides[int(np.argmin(sims))]
        else:
            cam, tid = max(sides, key=lambda side: (evidence_count(*side, False, "ok"), -similarity(side)))
        del self.bindings[cam][tid]
        self.blocked[(cam, tid, gid)] = self.frame + SETTINGS["verify_frames"]
        self.breaks.append(dict(frame=self.frame, camera=cam, local_id=int(tid), gid=int(gid), reason=reason))

    def _verify(self, groups):
        visible = {c: {o.local_id: o for o in groups[c]} for c in self.cameras}
        for (i, j) in self.pairs:
            for ti, gid in list(self.bindings[i].items()):
                if ti not in visible[i]:
                    continue
                for tj in [t for t, g in self.bindings[j].items() if g == gid and t in visible[j]]:
                    if self.bindings[i].get(ti) != gid or self.bindings[j].get(tj) != gid:
                        continue
                    key = (i, ti, j, tj)
                    verdict, reason = self._evidence((i, j), visible[i][ti], visible[j][tj])
                    if verdict == "ok":
                        self.strikes.pop(key, None)
                        self._learn(gid, visible[i][ti], visible[j][tj])
                    elif verdict == "conflict":
                        self.strikes[key] = self.strikes.get(key, 0) + 1
                        if self.strikes[key] >= SETTINGS["verify_frames"]:
                            del self.strikes[key]
                            self._release(gid, [(i, ti), (j, tj)], visible, reason)
        self.strikes = {k: n for k, n in self.strikes.items()
                        if self.bindings[k[0]].get(k[1]) is not None
                        and self.bindings[k[0]].get(k[1]) == self.bindings[k[2]].get(k[3])}

    def _merge(self, ga, gb, present):
        """Join two identities unless some camera currently shows both. The smaller G survives."""
        keep, drop = min(ga, gb), max(ga, gb)
        holders = {c: [t for t, g in self.bindings[c].items() if g in (ga, gb)] for c in self.cameras}
        if any(len([t for t in tids if t in present[c]]) > 1 for c, tids in holders.items()):
            return False
        for c, tids in holders.items():
            mapping = self.bindings[c]
            shown = [t for t in tids if t in present[c]]
            if shown:
                survivors = shown
            elif any(mapping[t] == keep for t in tids):
                survivors = [t for t in tids if mapping[t] == keep]
            else:
                survivors = tids
            for t in tids:
                if t in survivors:
                    mapping[t] = keep
                else:
                    del mapping[t]
        if drop in self.gallery:
            kept = self.gallery.get(keep)
            self.gallery[keep] = self.gallery.pop(drop) if kept is None else (kept + self.gallery.pop(drop)) / 2
        return True

    def _apply(self, key, length, present):
        """True when the pair is settled (bound or already shared), False while it is still a candidate."""
        i, li, j, lj = key
        ga, gb = self.bindings[i].get(li), self.bindings[j].get(lj)
        if ga is not None and ga == gb:
            return True
        if ga is not None and gb is not None:
            return length >= SETTINGS["merge_confirmation_frames"] and self._merge(ga, gb, present)
        if length < SETTINGS["confirmation_frames"]:
            return False
        gid = ga if ga is not None else gb
        if gid is not None:
            for cam, tid in ((i, li), (j, lj)):
                if any(g == gid and t != tid and t in present[cam] for t, g in self.bindings[cam].items()):
                    return False
                if self.blocked.get((cam, tid, gid), -1) >= self.frame:
                    return False
        else:
            gid = self.next_id
            self.next_id += 1
        for cam, tid in ((i, li), (j, lj)):
            mapping = self.bindings[cam]
            # A reappearing old local ID must not coexist with its replacement.
            for old in [t for t, g in mapping.items() if g == gid and t != tid]:
                del mapping[old]
            mapping[tid] = gid
        return True

    def update(self, groups):
        groups = {c: list(groups.get(c, [])) for c in self.cameras}
        present = {c: {o.local_id for o in groups[c]} for c in self.cameras}
        self.frame += 1
        self._verify(groups)
        previous, self.pending = self.pending, {}
        for pair in self.pairs:
            left, right = groups[pair[0]], groups[pair[1]]
            if not (left and right):
                continue
            for r, c in resolve(self._scores(pair, left, right, self._active(present))):
                key = (pair[0], left[r].local_id, pair[1], right[c].local_id)
                length = previous.get(key, 0) + 1
                if not self._apply(key, length, present):
                    self.pending[key] = length
        return {c: [self.bindings[c].get(o.local_id) for o in groups[c]] for c in self.cameras}
