import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from global_tracking import MultiCamTracker, Observation, observe
from pair_calibration import calibrate, load_calibration, project
from rig import PairGeometry
from run_multicam import align_frames


def pair_tracker(fundamental=None, seated_matrix=None):
    """İki kamera; ikinci kameranın noktaları zaten birinci kameranın pikselinde."""
    return MultiCamTracker([0, 1], {(0, 1): PairGeometry(np.eye(3), fundamental, seated_matrix)})


def step(tracker, left, right):
    out = tracker.update({0: left, 1: right})
    return [out[0], out[1]]


def obs(tid, x=50, embedding=(1., 0.), table=None, ground=True, inside=True):
    return Observation(tid, np.array([0, 0, 100, 100]), np.array([x, 50]) if ground else None,
                       table, np.asarray(embedding), inside)


class PairTests(unittest.TestCase):
    def test_fit_direction_and_independent_checks(self):
        p = [[15, 10], [70, 15], [15, 75], [68, 73], [30, 40], [50, 55], [30, 20], [40, 45]]
        pairs = [[[x + 8, y + 9], [x, y]] for x, y in p]
        sizes = [[100, 100], [100, 100]]
        cal = calibrate("E", [15, 16], sizes, pairs[:6], pairs[6:], [[1, 2]])
        np.testing.assert_allclose(project(np.asarray(cal["matrix"]), [10, 20]), [18, 29])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.json"
            path.write_text(json.dumps(cal))
            load_calibration(path, "E", [15, 16], sizes)
            with self.assertRaises(ValueError):
                load_calibration(path, "E", [16, 15], sizes)
            with self.assertRaises(ValueError):
                load_calibration(path, "E", [15, 16], [[50, 50]] * 2)
        pairs[-1][0][0] += 8
        with self.assertRaises(ValueError):
            calibrate("E", [15, 16], sizes, pairs[:6], pairs[6:], [])

    def test_sync_gap_or_short_camera(self):
        with self.assertRaisesRegex(ValueError, "2"):
            list(align_frames([[(1, 0, 1), (2, .2, 2)], [(1, 0, 3)]]))
        with self.assertRaisesRegex(ValueError, "2"):
            list(align_frames([[(1, 0, 1), (3, .4, 2)]] * 2))

    def test_confirmation_and_crossing(self):
        tr = pair_tracker()
        first = [obs(1), obs(2, 110, (0., 1.))]
        second = [obs(8), obs(9, 110, (0., 1.))]
        self.assertEqual(step(tr, first, second), [[None, None]] * 2)
        step(tr, first, [])
        for _ in range(2):
            self.assertEqual(step(tr, first, second), [[None, None]] * 2)
        ids = step(tr, first, second)
        self.assertEqual(ids[0], ids[1])
        self.assertNotEqual(*ids[0])
        crossing = [obs(8, 110, (0., 1.)), obs(9)]
        self.assertEqual(step(tr, first, crossing), ids)

    def test_handoff_and_retired_alias(self):
        tr = pair_tracker()
        for _ in range(3):
            gids = step(tr, [obs(1)], [obs(9)])
        gid = gids[0][0]
        self.assertEqual(step(tr, [], [obs(9)])[1], [gid])
        for _ in range(2):
            self.assertEqual(step(tr, [obs(4)], [obs(9)])[0], [None])
        self.assertEqual(step(tr, [obs(4)], [obs(9)]), [[gid], [gid]])
        self.assertEqual(step(tr, [obs(1), obs(4)], [obs(9)])[0], [None, gid])
        tr.remap(0, {4: 20}, set())
        self.assertEqual(step(tr, [obs(20)], [obs(9)])[0], [gid])
        tr.remap(0, {}, {20})
        self.assertFalse(tr.bindings[0])

    def test_seated_upper_body_assignment(self):
        # Rectified synthetic cameras with a vertical image offset of 15 px.
        F = np.array([[0., 0., 0.], [0., 0., -1.], [0., 1., 15.]])
        def seated(tid, y, table=1, shoulder_confidence=.9):
            kp = np.zeros((17, 3))
            kp[[0, 5, 6]] = [[50, y, .9], [40, y + 12, shoulder_confidence],
                              [60, y + 12, shoulder_confidence]]
            return Observation(tid, np.array([0, 0, 100, 120]), None, table, np.array([1., 0.]),
                               False, kp, "Sitting")

        left = [seated(i, y) for i, y in [(1, 15), (2, 40), (3, 65)]]
        right = [seated(i, y) for i, y in [(8, 80), (9, 30), (7, 55)]]
        tr = pair_tracker(F)
        for _ in range(2):
            self.assertEqual(step(tr, left, right), [[None] * 3] * 2)
        a, b = step(tr, left, right)
        self.assertEqual(len(set(a)), 3)
        self.assertEqual(b, [a[2], a[0], a[1]])

        for alternative in [seated(4, 80), seated(4, 30, table=2), seated(4, 30, shoulder_confidence=.1)]:
            tr = pair_tracker(F)
            for _ in range(3):
                self.assertEqual(step(tr, left[:1], [alternative]), [[None], [None]])
        legacy = pair_tracker()
        for _ in range(3):
            self.assertEqual(step(legacy, left[:1], right[1:2]), [[None], [None]])

    def test_seated_plane_resolves_two_seats_on_the_same_epipolar_line(self):
        fundamental = np.array([[0., 0., 0.], [0., 0., -1.], [0., 1., 15.]])
        seated_matrix = np.array([[1., 0., 25.], [0., 1., 15.], [0., 0., 1.]])

        def seated(tid, x, y):
            kp = np.zeros((17, 3))
            kp[[0, 5, 6]] = [[x, y, .9], [x - 10, y + 12, .9], [x + 10, y + 12, .9]]
            return Observation(tid, np.array([x - 20, 0, x + 20, 120]), None, 1,
                               np.array([1., 0.]), False, kp, "Sitting")

        left = [seated(1, 30, 25), seated(2, 120, 25)]
        right = [seated(8, 145, 40), seated(9, 55, 40)]
        epipolar_only = pair_tracker(fundamental)
        calibrated = pair_tracker(fundamental, seated_matrix)
        for _ in range(2):
            self.assertEqual(step(epipolar_only, left, right), [[None, None]] * 2)
            self.assertEqual(step(calibrated, left, right), [[None, None]] * 2)
        self.assertEqual(step(epipolar_only, left, right), [[None, None]] * 2)
        self.assertEqual(step(calibrated, left, right), [[1, 2], [2, 1]])

    def test_seated_ambiguity_and_overlap(self):
        tr = pair_tracker()
        a = obs(1, table=3, ground=False)
        b = obs(9, table=3, ground=False)
        for _ in range(4):
            self.assertEqual(step(tr, [a], [b, obs(8, table=3, ground=False)]), [[None], [None, None]])
            self.assertEqual(step(tr, [a], [obs(9, table=1, ground=False)]), [[None], [None]])
            self.assertEqual(step(tr, [a], [obs(9, table=3, inside=False)]), [[None], [None]])
        for _ in range(3):
            gids = step(tr, [a], [b])
        self.assertEqual(gids, [[1], [1]])
        hull = np.float32([[0, 0], [80, 0], [80, 80], [0, 80]])
        kp = np.zeros((17, 3))
        kp[15:] = [30, 95, .9]
        det = observe(1, [20, 20, 50, 100], kp, "Standing", 3, np.ones(2), hull, np.eye(3))
        self.assertFalse(det.inside)


class VerificationTests(unittest.TestCase):
    # Box height is 100: consistent up to 50 px, contradicting beyond 100 px, undecided in between.
    def test_track_that_switched_person_releases_the_id(self):
        tr = pair_tracker()
        for _ in range(5):
            ids = step(tr, [obs(1, 50)], [obs(8, 55)])
        gid = ids[0][0]
        # cam1's local track 8 jumps onto another person: far away and different appearance.
        for frame in range(5):
            ids = step(tr, [obs(1, 50)], [obs(8, 300, (0., 1.))])
            if frame < 4:
                self.assertEqual(ids, [[gid], [gid]])
        self.assertEqual(ids, [[gid], [None]])
        self.assertEqual([(b["camera"], b["local_id"], b["gid"], b["reason"]) for b in tr.breaks],
                         [(1, 8, gid, "zemin")])

    def test_noise_and_missing_evidence_do_not_break(self):
        tr = pair_tracker()
        for _ in range(3):
            ids = step(tr, [obs(1, 50)], [obs(8, 55)])
        gid = ids[0][0]
        for frame in range(20):
            right = obs(8, 50 + 80 * (frame % 2)) if frame % 3 else obs(8, ground=False)
            self.assertEqual(step(tr, [obs(1, 50)], [right]), [[gid], [gid]])
        self.assertEqual(tr.breaks, [])


class AppearanceOnlyTests(unittest.TestCase):
    def test_pair_without_geometry_uses_appearance_only(self):
        tr = MultiCamTracker([0, 1], {(0, 1): PairGeometry(None, None, None)})
        same, other = obs(8), obs(9, embedding=(.6, .8))
        for _ in range(2):
            self.assertEqual(step(tr, [obs(1)], [same]), [[None], [None]])
        self.assertEqual(step(tr, [obs(1)], [same]), [[1], [1]])
        tr = MultiCamTracker([0, 1], {(0, 1): PairGeometry(None, None, None)})
        for _ in range(4):
            self.assertEqual(step(tr, [obs(1)], [other]), [[None], [None]])


def identity_tracker(cams):
    from itertools import combinations
    from global_tracking import MultiCamTracker
    from rig import PairGeometry
    return MultiCamTracker(list(cams), {p: PairGeometry(np.eye(3), None, None) for p in combinations(cams, 2)})


class MultiCamTests(unittest.TestCase):
    # Box height is 100, so two ground points match when they are at most 50 px apart.
    def test_indirect_link_shares_id(self):
        tr = identity_tracker([13, 14, 15])
        groups = {13: [obs(1, 50)], 14: [obs(2, 60)], 15: [obs(3, 105)]}
        for _ in range(3):
            ids = tr.update(groups)
        self.assertIsNotNone(ids[13][0])
        self.assertEqual(ids[13], ids[14])
        self.assertEqual(ids[14], ids[15])

    def test_two_groups_merge_after_cross_edge(self):
        tr = identity_tracker([13, 14, 15, 16])
        apart = {13: [obs(1, 50)], 14: [obs(2, 50)], 15: [obs(3, 300)], 16: [obs(4, 300)]}
        for _ in range(3):
            ids = tr.update(apart)
        g1, g2 = ids[13][0], ids[15][0]
        self.assertEqual((ids[14][0], ids[16][0]), (g1, g2))
        self.assertNotEqual(g1, g2)
        together = {13: [obs(1, 50)], 14: [obs(2, 50)], 15: [obs(3, 70)], 16: [obs(4, 70)]}
        for _ in range(5):
            ids = tr.update(together)
            self.assertNotEqual(ids[13][0], ids[15][0])
        ids = tr.update(together)
        self.assertEqual({ids[c][0] for c in (13, 14, 15, 16)}, {min(g1, g2)})

    def test_merge_rejected_when_camera_conflict(self):
        tr = identity_tracker([13, 14, 15])
        for _ in range(3):
            ids = tr.update({13: [obs(1, 50)], 14: [obs(2, 50), obs(3, 300)], 15: [obs(4, 300)]})
        g1, g2 = ids[14]
        self.assertNotEqual(g1, g2)
        # cam15:4 jumps next to G1 while still bound to G2: G1 and G2 can never merge (cam14 shows both), and the
        # contradicting G2 link breaks, so cam15:4 releases G2 and joins G1.
        for _ in range(8):
            ids = tr.update({13: [obs(1, 50)], 14: [obs(2, 50), obs(3, 300)], 15: [obs(4, 60)]})
            self.assertEqual(ids[14], [g1, g2])
        self.assertEqual(ids, {13: [g1], 14: [g1, g2], 15: [g1]})
        self.assertEqual([(b["camera"], b["local_id"], b["gid"]) for b in tr.breaks], [(15, 4, g2)])

    def test_single_camera_person_stays_local(self):
        tr = identity_tracker([13, 14])
        for _ in range(10):
            self.assertEqual(tr.update({13: [obs(1)], 14: []}), {13: [None], 14: []})

    def test_no_duplicate_gid_in_camera(self):
        # Five people walk on crossing paths; each camera sees a random subset and gives them its own local IDs.
        rng = np.random.default_rng(0)
        cams = [13, 14, 15, 16]
        tr = identity_tracker(cams)
        start, speed = rng.uniform(0, 300, 5), rng.uniform(-6, 6, 5)
        bound = 0
        for frame in range(200):
            x = start + speed * frame
            groups = {c: [obs(10 * c + p, float(x[p] + rng.normal(0, 3))) for p in range(5) if rng.random() < .8]
                      for c in cams}
            for c, gids in tr.update(groups).items():
                shown = [g for g in gids if g is not None]
                bound += len(shown)
                self.assertEqual(len(shown), len(set(shown)), f"frame {frame}, cam{c}: {gids}")
        self.assertGreater(bound, 500)


class LayoutTests(unittest.TestCase):
    def test_compose_panes_layouts(self):
        from run_multicam import compose_panes
        pane = np.full((540, 960, 3), 7, np.uint8)
        self.assertEqual(compose_panes([pane] * 2).shape, (540, 1920, 3))
        self.assertEqual(compose_panes([pane] * 4).shape, (1080, 1920, 3))
        three = compose_panes([pane] * 3)
        self.assertEqual(three.shape, (1080, 1920, 3))
        self.assertFalse(three[540:, 960:].any())
        self.assertTrue(three[540:, :960].all())
