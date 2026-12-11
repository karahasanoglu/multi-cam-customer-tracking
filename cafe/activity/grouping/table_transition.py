"""Confirm contextual table transitions without changing pose classification."""
from collections import deque

import cv2
import numpy as np

from cafe import config
from cafe.tracking.zones import at_counter, center, head_y, legs_hidden, table_dist, table_of


SOURCE_FRAME_STEP = 6
TRACK_GAP = 60
SEAT_FRAMES = 2
MOVE_FRAMES = 2
AWAY_FRAMES = 4
QUEUE_STAND_FRAMES = 2
QUEUE_CLEAR_FRAMES = 3
SIT = .5
MIN_QUEUE_DROP = .14
PROVISIONAL_SIT = .72
CONFIRMED_SIT = .78
SEAT_RECHECK_SECONDS = 3.2
SEAT_RECHECK_FRAMES = 3
MIN_SEAT_MOVEMENT = .18
MIN_TABLE_ADVANTAGE = .10


def pose_position(box, kpts):
    x, _ = center(box)
    shoulder = kpts[5:7]
    torso = float(shoulder[:, 1].mean()) if (shoulder[:, 2] >= config.KPT_CONF_THR).all() else None
    return np.array([x, box[3]]), max(float(box[3] - box[1]), 1.), head_y(kpts), torso, float(box[1])


def height_change(old, new):
    head = old[2] - new[2] if old[2] is not None and new[2] is not None else None
    body = old[3] - new[3] if old[3] is not None and new[3] is not None else old[4] - new[4]
    return min(head, body) if head is not None else None


def clear_height_shift(old, new, direction, minimum):
    if any(q is None for q in (old[2], old[3], new[2], new[3])):
        return False
    return all(direction * (old[i] - new[i]) >= minimum for i in (2, 3, 4))


class Membership:
    """Keep a seat until movement confirms departure, and gate entry on queue context."""

    def __init__(self):
        self.table = self.pending = self.rest = self.last_frame = None
        self.seat_count = self.rise_count = self.far_count = 0
        self.queue_votes = self.queue_clear_count = 0
        self.queue_locked = False
        self.confirmed_standing = False
        self.standing_pos = deque(maxlen=3)
        self.provisional_seat = None
        self.reseat_candidate, self.reseat_count = None, 0

    def _clear_seat_review(self):
        self.provisional_seat = None
        self.reseat_candidate, self.reseat_count = None, 0

    def _refine_seat(self, frame, zones, box, pos, p_sit, blocked):
        """Correct a weak first assignment once as the person settles."""
        if self.provisional_seat is None:
            return
        started, origin, height = self.provisional_seat
        if frame - started > SEAT_RECHECK_SECONDS * config.FPS * SOURCE_FRAME_STEP:
            self._clear_seat_review()
            return
        point = center(box)
        candidate = table_of(zones, box)
        if (blocked or p_sit < CONFIRMED_SIT or candidate is None or candidate == self.table
                or np.linalg.norm(np.asarray(point) - origin) < MIN_SEAT_MOVEMENT * height):
            self.reseat_candidate, self.reseat_count = None, 0
            return
        current_distance = table_dist(zones["table"][self.table], point)
        candidate_distance = table_dist(zones["table"][candidate], point)
        if current_distance - candidate_distance < MIN_TABLE_ADVANTAGE * pos[1]:
            self.reseat_candidate, self.reseat_count = None, 0
            return
        self.reseat_count = self.reseat_count + 1 if candidate == self.reseat_candidate else 1
        self.reseat_candidate = candidate
        if self.reseat_count >= SEAT_RECHECK_FRAMES:
            self.table, self.rest = candidate, pos
            self.rise_count = self.far_count = 0
            self._clear_seat_review()

    def observe(self, frame, zones, box, kpts, p_sit):
        if self.last_frame is not None and frame - self.last_frame > SOURCE_FRAME_STEP:
            self.pending = None
            self.seat_count = self.rise_count = self.far_count = self.queue_votes = 0
            self.queue_clear_count = 0
            self.reseat_candidate, self.reseat_count = None, 0
            if frame - self.last_frame >= TRACK_GAP:
                self.table = self.rest = None
                self.confirmed_standing = self.queue_locked = False
                self.standing_pos.clear()
                self._clear_seat_review()
        self.last_frame = frame
        if box is None:
            self.pending = None
            self.seat_count = self.rise_count = self.far_count = self.queue_votes = 0
            self.queue_clear_count = 0
            self.reseat_candidate, self.reseat_count = None, 0
            return self.table

        pos = pose_position(box, kpts)
        foot, h = pos[:2]
        depth = max((cv2.pointPolygonTest(poly, tuple(map(float, foot)), True) / h
                     for poly in zones.get("queue_zone", ())), default=-1.)
        inside = depth >= 0.
        # Require actual standing evidence before the queue can veto a seat.
        # Some polygons overlap bounding box feet of already seated people.
        counter = at_counter(zones, box) and legs_hidden(kpts)
        sitting = p_sit >= SIT and not counter
        self.queue_votes = self.queue_votes + 1 if self.table is None and not sitting and inside else 0
        self.queue_clear_count = self.queue_clear_count + 1 if depth < -.035 else 0
        if self.queue_votes >= QUEUE_STAND_FRAMES:
            self.queue_locked = True
        elif self.queue_clear_count >= QUEUE_CLEAR_FRAMES:
            self.queue_locked = False
        if self.table is not None:
            distance = table_dist(zones["table"][self.table], center(box)) / h
            far = distance > config.TABLE_MAX_DIST
            old = self.rest
            foot_drift = np.linalg.norm(foot - old[0]) / old[1]
            change = height_change(old, pos)
            rises = change is not None and change >= config.TABLE_LEAVE_RISE * old[1]
            moves = foot_drift >= config.TABLE_LEAVE_MOVE
            physically_leaving = not sitting and (rises or moves)
            self.rise_count = self.rise_count + 1 if physically_leaving else 0
            self.far_count = self.far_count + 1 if far else 0
            decisive = (p_sit <= .25 and foot_drift <= .26
                        and clear_height_shift(old, pos, 1, .18 * old[1]))
            left = decisive or self.rise_count >= MOVE_FRAMES or self.far_count >= AWAY_FRAMES
            if left:
                self.table = self.rest = None
                self.confirmed_standing = not sitting
                self.rise_count = self.far_count = 0
                self._clear_seat_review()
            elif sitting and not far and foot_drift < .16 and (change is None or abs(change) < .09 * h):
                self.rest = pos
            if self.table is not None:
                self._refine_seat(frame, zones, box, pos, p_sit, counter)
            return self.table
        if not sitting:
            self.pending, self.seat_count = None, 0
            if p_sit < .42 and not counter:
                self.standing_pos.append(pos)
                self.confirmed_standing = self.confirmed_standing or len(self.standing_pos) >= 2
            return None

        table = table_of(zones, box)
        if table is None:
            self.pending, self.seat_count = None, 0
            return None
        self.seat_count = self.seat_count + 1 if table == self.pending else 1
        self.pending = table
        if self.queue_locked:
            # Allow a genuine sit in spatially overlapping queue/chair areas
            # only when the upper body lowers at a stable foot position.
            stand = self.standing_pos[-1] if self.standing_pos else None
            change = height_change(stand, pos) if stand is not None else None
            if (change is None or change > -MIN_QUEUE_DROP * h
                    or np.linalg.norm(foot - stand[0]) > .32 * h or p_sit < .72):
                self.seat_count = 0
                return None
        stand = self.standing_pos[-1] if self.standing_pos else None
        decisive = (stand is not None and p_sit >= .80
                    and np.linalg.norm(foot - stand[0]) <= .25 * h
                    and clear_height_shift(stand, pos, -1, .17 * h))
        if decisive or not self.confirmed_standing or self.seat_count >= SEAT_FRAMES:
            self.table, self.rest = table, pos
            if p_sit < PROVISIONAL_SIT:
                self.provisional_seat = (frame, np.asarray(center(box)), h)
            self.pending, self.seat_count = None, 0
            self.rise_count = self.far_count = 0
            self.standing_pos.clear()
            self.confirmed_standing = self.queue_locked = False
        return self.table
