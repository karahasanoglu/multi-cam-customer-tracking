import unittest

import numpy as np
import pandas as pd

from cafe.multicam import pair_llr as pl
from cafe.multicam import tracklet_ids as ti
from cafe.multicam.geometry import unit_vector
from test_world_tracking import P, person


def feat(agree, contra, cos=None, n=20):
    return np.array([agree, contra, .65 if cos is None else cos, 1.0 if cos is None else 0.0, np.log(n)]), n


class PairLlrTests(unittest.TestCase):
    def test_the_curve_rises_with_the_score_and_is_clipped(self):
        rng = np.random.default_rng(0)
        x, y = pl._iso_llr(rng.normal(.8, .1, 200), rng.normal(.3, .1, 400), 4.0)
        self.assertTrue(np.all(np.diff(y) >= -1e-12))
        self.assertGreater(np.interp(.9, x, y), 2)
        self.assertLess(np.interp(.2, x, y), -2)
        self.assertLessEqual(np.abs(y).max(), 4.0)

    def test_self_labels_come_from_transitive_matches_and_same_camera_exclusions(self):
        A = [(1, 1, 0), (2, 1, 0), (3, 1, 0)]
        B = [(1, 2, 0), (2, 2, 0), (3, 2, 0)]
        feats = {}
        for group in (A, B):
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    feats[(a, b)] = feat(.5, 0, .8)
        for a in A:
            for b in B:
                if a[0] != b[0]:
                    feats[tuple(sorted((a, b)))] = feat(0, .4, .3)
        cannot = {(A[1], B[1]), (A[0], B[0]), (A[2], B[2])}
        strong, geo1, geo0, app1, app0 = pl.self_labels(feats, cannot)
        self.assertEqual(len(strong), 6)
        self.assertIn((A[0], A[2]), geo1)                       # A0 ~ A1 ~ A2
        self.assertIn(tuple(sorted((A[0], B[1]))), geo0)        # A0 ~ A1, A1 ile B1 aynı kamerada birlikte
        self.assertFalse(geo1 & geo0)
        self.assertFalse(app1 & app0)

    def test_a_missing_appearance_adds_nothing(self):
        frames = {(1, 1, 0): set(range(20)), (2, 1, 0): set(range(20))}
        model = dict(geo=None, app=(np.array([0., 1.]), np.array([-3., 3.])), counts={}, frames=frames)
        model["counts"] = {(1, f): 2 for f in range(20)} | {(2, f): 2 for f in range(20)}
        key = ((1, 1, 0), (2, 1, 0))
        without = pl.weight(model, key, *feat(.3, 0))
        model["app"] = None
        self.assertAlmostEqual(without, pl.weight(model, key, *feat(.3, 0, .9)))

    def test_without_enough_samples_hard_constraints_still_separate_people(self):
        ev, rows = ti.Evidence([1, 2], P), []
        for f in range(1, 11):
            ev.add(f, {1: [person(1, 7, (-1, 0), look=0), person(1, 8, (1, 0), look=1)],
                       2: [person(2, 3, (-1, 0), look=0), person(2, 4, (1, 0), look=1)]})
            rows += [(f, 1, 7), (f, 1, 8), (f, 2, 3), (f, 2, 4)]
        rows = pd.DataFrame(rows, columns=["frame", "camera", "local_id"])
        gid, report = ti.assign(rows, ev, ti.LLR_MODEL)
        ids = {(c, l): set(gid[(rows.camera == c) & (rows.local_id == l)]) for c, l in ((1, 7), (1, 8), (2, 3), (2, 4))}
        self.assertEqual(ids[(1, 7)], ids[(2, 3)])
        self.assertEqual(ids[(1, 8)], ids[(2, 4)])
        self.assertNotEqual(ids[(1, 7)], ids[(1, 8)])
        self.assertEqual(report["pair_model"], "llr")

    def _large_llr_dataset(self, n_people=10):
        """Synthetic 3-camera dataset producing >=20 transitive geo1, geo0, app1, app0 pairs."""
        feats, frames, cannot = {}, {}, set()
        for p in range(1, n_people + 1):
            nodes = [(c, p, 0) for c in (1, 2, 3)]
            for n in nodes:
                frames[n] = set(range(1, 21))
            for i, a in enumerate(nodes):
                for b in nodes[i + 1:]:
                    feats[(a, b)] = feat(.55, .01, .82, n=20)
        for c in (1, 2, 3):
            for p1 in range(1, n_people + 1):
                for p2 in range(p1 + 1, n_people + 1):
                    cannot.add(((c, p1, 0), (c, p2, 0)))
        for p1 in range(1, n_people + 1):
            for p2 in range(1, n_people + 1):
                if p1 == p2:
                    continue
                for c1 in (1, 2, 3):
                    for c2 in (c1 + 1, 3):
                        if c2 > 3:
                            continue
                        a, b = (c1, p1, 0), (c2, p2, 0)
                        key = (a, b) if a < b else (b, a)
                        if key not in feats:
                            feats[key] = feat(.01, .45, .25, n=20)
        return feats, frames, cannot

    def test_em_rounds_zero_succeeds_without_unbound_error(self):
        feats, frames, cannot = self._large_llr_dataset()
        model = pl.fit(feats, frames, cannot, cfg=pl.LlrConfig(em_rounds=0))
        self.assertIsNotNone(model["geo"])
        self.assertIsNotNone(model["app"])
        self.assertNotIn("em_same", model["samples"])

    def test_em_refines_curves_when_samples_meet_threshold(self):
        feats, frames, cannot = self._large_llr_dataset()
        model = pl.fit(feats, frames, cannot, cfg=pl.LlrConfig(em_rounds=5))
        self.assertIsNotNone(model["geo"])
        self.assertIsNotNone(model["app"])
        self.assertGreater(model["samples"].get("em_same", 0.0), 0.0)
        same_w = pl.weight(model, ((1, 1, 0), (2, 1, 0)), *feat(.55, .01, .82, n=20))
        diff_w = pl.weight(model, ((1, 1, 0), (2, 2, 0)), *feat(.01, .45, .25, n=20))
        self.assertGreater(same_w, diff_w)


class ConstraintTests(unittest.TestCase):
    def test_views_that_never_meet_in_3d_cannot_be_one_person(self):
        ev = ti.Evidence([1, 2], P)
        for f in range(1, 11):
            ev.add(f, {1: [person(1, 7, (-1, 0))], 2: [person(2, 3, (-1, 0)), person(2, 4, (1.5, 0))]})
        node = ti.node_of({})
        cannot = ti.xcam_cannot(ev, node, set())
        self.assertIn(((1, 7, 0), (2, 4, 0)), cannot)
        self.assertNotIn(((1, 7, 0), (2, 3, 0)), cannot)

    def test_a_track_that_resumes_nearby_is_linked_in_time(self):
        u, v, far = (1, 1, 0), (1, 2, 0), (1, 3, 0)
        frames = {u: set(range(1, 11)), v: set(range(13, 20)), far: set(range(13, 20))}
        ends = {u: (2.0, np.array([0., 0.]), 2)}
        starts = {u: (0.0, np.array([0., 0.]), 2), v: (2.4, np.array([.2, 0.]), 2), far: (2.4, np.array([3., 0.]), 2)}
        edges = ti.temporal_edges(frames, starts, ends, {}, None, set())
        self.assertIn((u, v), edges)
        self.assertNotIn((u, far), edges)

    def test_a_temporal_link_never_crosses_a_scene_cut(self):
        u, v = (1, 1, 0), (1, 2, 0)
        frames = {u: set(range(1, 11)), v: set(range(12, 20))}
        ends = {u: (2.0, np.array([0., 0.]), 2)}
        starts = {u: (0.0, np.array([0., 0.]), 2), v: (2.2, np.array([.1, 0.]), 2)}
        self.assertIn((u, v), ti.temporal_edges(frames, starts, ends, {}, None, set()))
        self.assertEqual(ti.temporal_edges(frames, starts, ends, {}, None, set(), scene_cuts=[12]), {})

    def test_one_id_is_never_on_two_boxes_of_a_camera_frame(self):
        a, b, other = (1, 1, 0), (1, 2, 0), (2, 5, 0)
        rows = pd.DataFrame([(f, 1, 1) for f in range(1, 11)] + [(f, 1, 2) for f in range(10, 13)],
                            columns=["frame", "camera", "local_id"])
        keys = [a] * 10 + [b] * 3
        gid = np.ones(len(rows), int)
        out, changed = ti.resolve_duplicates(keys, rows, gid, [{a, b}, {other}], {(b, other): 2.0})
        self.assertEqual(changed, 1)
        dup = pd.DataFrame(dict(frame=rows.frame, camera=rows.camera, g=out)).duplicated().sum()
        self.assertEqual(dup, 0)
        self.assertEqual(out[10], 2)          # b'nin çakışan kutusu b'ye en yakın kümeye
        self.assertTrue((out[11:] == 1).all())  # b'nin öbür kareleri değişmez

    def test_camera_normalisation_removes_a_camera_tint(self):
        ev = ti.Evidence([1, 2], P)
        tint = {1: np.zeros(8), 2: np.full(8, .4)}
        for f in range(1, 21):
            groups = {}
            for c in (1, 2):
                obs = []
                for k, xy in ((0, (-1, 0)), (1, (1, 0))):
                    o = person(c, k + 1, xy, look=k)
                    o.embedding = o.embedding + tint[c]
                    obs.append(o)
                groups[c] = obs
            ev.add(f, groups)
        norm = ti.camera_normalizer(ev)
        e1 = norm(1, unit_vector(np.eye(8)[0]))
        e2 = norm(2, unit_vector(np.eye(8)[0] + tint[2]))
        other = norm(2, unit_vector(np.eye(8)[1] + tint[2]))
        self.assertGreater(unit_vector(e1) @ unit_vector(e2), unit_vector(e1) @ unit_vector(other))


if __name__ == "__main__":
    unittest.main()
