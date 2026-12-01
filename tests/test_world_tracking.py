import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from camera_model import Camera
from world_tracking import Observation, WorldTracker


def look_at(centre, target=(0., 0., 1.)):
    z = np.subtract(target, centre); z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x)
    return Camera(700., 0., np.array([x, np.cross(z, x), z]), np.asarray(centre, float), (1920, 1080))


CAMS = {1: look_at((0., -4., 2.5)), 2: look_at((4., 0., 2.5))}
P = {c: m.K @ np.column_stack([m.R, -m.R @ m.C]) for c, m in CAMS.items()}


def embedding(k):
    e = np.zeros(8); e[k] = 1.
    return e


def person(cam, tid, xy, posture="Standing", table=None, look=0):
    """A synthetic observation: nose, shoulders and hips of a person standing (shoulders 1.4 m, feet visible) or
    seated (shoulders 1.0 m, feet hidden) at xy."""
    m, (x, y) = CAMS[cam], xy
    h = 1.4 if posture == "Standing" else 1.0
    kp = np.zeros((17, 3))
    for k, point in {0: (x, y, h + .25), 5: (x - .2, y, h), 6: (x + .2, y, h), 11: (x - .15, y, h - .5),
                     12: (x + .15, y, h - .5)}.items():
        kp[k] = [*m.project(point, raw=False)[0], .9]
    top = m.project((x, y, h + .4), raw=False)[0]
    bottom = m.project((x, y, 0. if posture == "Standing" else h - .9), raw=False)[0]
    width = abs(bottom[1] - top[1]) * .4
    box = np.array([top[0] - width, top[1], top[0] + width, bottom[1]])
    feet = m.project((x, y, 0.), raw=False)[0] if posture == "Standing" else None
    return Observation(tid, box, feet, table, embedding(look), kp, posture)


def step(tracker, groups):
    out = tracker.update(groups)
    return {c: dict(zip([o.local_id for o in groups[c]], out[c])) for c in groups}


class WorldTrackerTests(unittest.TestCase):
    def tracker(self):
        return WorldTracker([1, 2], P, 5.0)

    def test_person_seen_by_two_cameras_has_one_id_from_the_first_frame(self):
        out = step(self.tracker(), {1: [person(1, 7, (0, 0))], 2: [person(2, 3, (0, 0))]})
        self.assertEqual(out[1][7], out[2][3])

    def test_person_seen_by_one_camera_gets_an_id_at_once(self):
        out = step(self.tracker(), {1: [person(1, 7, (0, 0))], 2: []})
        self.assertIsNotNone(out[1][7])

    def test_two_people_keep_separate_ids(self):
        tr = self.tracker()
        for _ in range(10):
            out = step(tr, {1: [person(1, 1, (-.8, 0), look=0), person(1, 2, (.8, .5), look=1)],
                            2: [person(2, 5, (-.8, 0), look=0), person(2, 6, (.8, .5), look=1)]})
        self.assertEqual(out[1][1], out[2][5])
        self.assertEqual(out[1][2], out[2][6])
        self.assertNotEqual(out[1][1], out[1][2])

    def test_seated_people_need_the_same_table(self):
        out = step(self.tracker(), {1: [person(1, 1, (0, 0), "Sitting", table=1)],
                                    2: [person(2, 5, (0, 0), "Sitting", table=2)]})
        self.assertNotEqual(out[1][1], out[2][5])

    def test_tracks_one_camera_showed_together_are_never_merged(self):
        tr = self.tracker()
        step(tr, {1: [person(1, 1, (0, 0), look=0), person(1, 2, (1.5, 1.5), look=1)], 2: []})
        for _ in range(10):
            out = step(tr, {1: [person(1, 1, (0, 0), look=0)], 2: [person(2, 6, (1.5, 1.5), look=1)]})
        self.assertNotEqual(out[1][1], out[2][6])

    def test_a_seated_id_handed_to_a_walker_is_taken_back_at_once(self):
        tr = self.tracker()
        seated = lambda cam, tid: person(cam, tid, (0, 0), "Sitting", table=1, look=0)
        for _ in range(10):
            out = step(tr, {1: [seated(1, 1)], 2: [seated(2, 5)]})
        gid = out[1][1]
        # Camera 2's local tracker now gives local ID 5 to someone walking 2 m away who looks different.
        for _ in range(3):
            out = step(tr, {1: [seated(1, 1)], 2: [person(2, 5, (-1.5, 1.5), look=4)]})
        self.assertEqual(out[1][1], gid)
        self.assertNotEqual(out[2][5], gid)
        self.assertEqual(tr.breaks[-1]["reason"], "sıçrama")

    def _seated_then(self, cam2_view):
        tr = self.tracker()
        seated = lambda cam, tid: person(cam, tid, (0, 0), "Sitting", table=1, look=0)
        for _ in range(10):
            out = step(tr, {1: [seated(1, 1)], 2: [seated(2, 5)]})
        gid = out[1][1]
        for _ in range(3):
            out = step(tr, {1: [seated(1, 1)], 2: [cam2_view]})
        return tr, gid, out

    def test_a_seated_id_handed_to_someone_standing_in_front_is_released(self):
        # Camera 2's local tracker gives local ID 5 to someone standing between it and the seated person.
        tr, gid, out = self._seated_then(person(2, 5, (1.0, 0), look=4))
        self.assertEqual(out[1][1], gid)
        self.assertNotEqual(out[2][5], gid)
        self.assertIn("kalkış", [b["reason"] for b in tr.breaks])

    def test_a_person_who_stands_up_keeps_the_id(self):
        tr = self.tracker()
        for _ in range(10):
            out = step(tr, {c: [person(c, t, (0, 0), "Sitting", table=1, look=0)] for c, t in ((1, 1), (2, 5))})
        gid = out[1][1]
        for _ in range(5):
            out = step(tr, {c: [person(c, t, (0, 0), look=0)] for c, t in ((1, 1), (2, 5))})
        self.assertEqual(out[1][1], gid)
        self.assertEqual(out[2][5], gid)
        self.assertEqual(tr.breaks, [])

    def test_ids_swapped_in_the_queue_are_given_back_after_it(self):
        tr = WorldTracker([1], P, 5.0)
        for _ in range(5):  # alone, outside the queue
            out = step(tr, {1: [person(1, 1, (-1.5, 0), look=0), person(1, 2, (1.5, 0), look=1)]})
        ga, gb = out[1][1], out[1][2]
        for _ in range(5):  # in the queue the local tracker swaps them: local 1 now shows the second person
            tr.update({1: [person(1, 1, (.3, 0), look=1), person(1, 2, (-.3, 0), look=0)]}, queue={1: {1, 2}})
        for _ in range(7):  # out of the queue, alone again
            out = tr.update({1: [person(1, 1, (1.5, 0), look=1), person(1, 2, (-1.5, 0), look=0)]}, queue={1: set()})
        self.assertEqual(out[1], [gb, ga])
        self.assertEqual({r["old"] for r in tr.relabels}, {ga, gb})

    def _shown_together(self, frames):
        """Two tracks of one person (camera 1, camera 2) after camera 1 has shown both in the same frames."""
        tr = self.tracker()
        first = step(tr, {1: [person(1, 1, (0, 0), look=0)], 2: []})[1][1]
        second = step(tr, {1: [], 2: [person(2, 5, (0, 0), look=3)]})[2][5]
        for track in (tr.tracks[first], tr.tracks[second]):
            track.visible[1] = track.visible.get(1, set()) | set(range(-frames, 0))
        for _ in range(4):
            step(tr, {1: [person(1, 1, (0, 0), look=0)], 2: [person(2, 5, (0, 0), look=3)]})
        return tr.resolve(second) == first

    def test_one_frame_shown_together_does_not_keep_one_person_apart(self):
        self.assertTrue(self._shown_together(1))

    def test_tracks_shown_together_for_several_frames_stay_apart(self):
        self.assertFalse(self._shown_together(2))

    def test_a_merged_id_resolves_to_the_older_one(self):
        tr = self.tracker()
        first = step(tr, {1: [person(1, 1, (0, 0), look=0)], 2: []})[1][1]
        # Looks unlike the track (another light, another side): a new track, until the views agree in 3D.
        second = step(tr, {1: [], 2: [person(2, 5, (0, 0), look=3)]})[2][5]
        self.assertNotEqual(first, second)
        for _ in range(4):
            step(tr, {1: [person(1, 1, (0, 0), look=0)], 2: [person(2, 5, (0, 0), look=3)]})
        self.assertEqual(tr.resolve(second), first)


if __name__ == "__main__":
    unittest.main()
