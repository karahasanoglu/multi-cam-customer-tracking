import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from cafe.core.multicam import tracklet_ids as ti
from test_world_tracking import P, person

MODEL = dict(features=list(ti.FEATURES), coef=[9.3, -6.7, 2.3, .1, .4], intercept=-3.4, bias=1.0)


def clip(frames, views):
    """views: {(kamera, yerel id): (yer, görünüş)}; her karede hepsi görünür. Dönüş: (kanıt, satırlar)."""
    ev = ti.Evidence([1, 2], P)
    rows = []
    for f in range(1, frames + 1):
        groups = {1: [], 2: []}
        for (cam, local), (xy, look) in views.items():
            groups[cam].append(person(cam, local, xy, look=look))
            rows.append((f, cam, local))
        ev.add(f, groups)
    return ev, pd.DataFrame(rows, columns=["frame", "camera", "local_id"])


def ids(rows, gid):
    return {(c, l): set(gid[(rows.camera == c) & (rows.local_id == l)]) for c, l in
            rows[["camera", "local_id"]].drop_duplicates().itertuples(index=False)}


class TrackletIdsTests(unittest.TestCase):
    def test_a_box_behind_another_is_less_visible(self):
        front, behind = [0, 100, 100, 400], [10, 50, 110, 300]
        vis = ti.visibility([behind, front])
        self.assertLess(vis[0], .5)
        self.assertEqual(vis[1], 1.0)

    def test_each_person_gets_one_id_in_both_cameras(self):
        ev, rows = clip(10, {(1, 7): ((-1, 0), 0), (2, 3): ((-1, 0), 0), (1, 8): ((1, 0), 1), (2, 4): ((1, 0), 1)})
        gid, report = ti.assign(rows, ev, MODEL)
        out = ids(rows, gid)
        self.assertEqual(out[(1, 7)], out[(2, 3)])
        self.assertEqual(out[(1, 8)], out[(2, 4)])
        self.assertNotEqual(out[(1, 7)], out[(1, 8)])
        self.assertEqual(report["ids"], 2)

    def test_tracks_seen_together_in_one_camera_never_share_an_id(self):
        frames = {(1, 1): set(range(10)), (1, 2): set(range(10)), (2, 1): set(range(10))}
        weights = {((1, 1), (2, 1)): 5.0, ((1, 2), (2, 1)): 5.0}
        clusters = ti.gaec(sorted(frames), weights, ti.cannot_links(frames))
        self.assertEqual(len(clusters), 2)
        self.assertFalse(any({(1, 1), (1, 2)} <= c for c in clusters))

    def test_a_short_overlap_at_a_hand_over_is_allowed(self):
        frames = {(1, 1): set(range(10)), (1, 2): set(range(9, 20))}
        self.assertEqual(ti.cannot_links(frames), set())

    def test_a_queue_relabel_splits_the_local_track(self):
        node = ti.node_of(ti.cuts_from_relabels([dict(camera=1, local_id=5, since=30)]))
        self.assertNotEqual(node(1, 5, 29), node(1, 5, 30))
        self.assertEqual(node(1, 5, 30), node(1, 5, 80))
        self.assertEqual(node(1, 6, 29), node(1, 6, 30))

    def test_a_scene_cut_is_a_change_in_every_camera_at_once(self):
        rng = np.random.default_rng(0)
        a, b = (rng.integers(0, 255, (72, 128, 3), dtype=np.uint8) for _ in range(2))
        detector = ti.CutDetector()
        self.assertFalse(detector.update([a, a]))
        self.assertFalse(detector.update([a, a]))
        self.assertFalse(detector.update([a, b]))   # yalnız bir kamera değişti
        self.assertTrue(detector.update([b, a]))    # ikisi de değişti

    def test_tracks_running_through_a_scene_cut_are_split(self):
        # Kesmeden önce (1, 7) ile (2, 3) aynı kişi; sonra yerel izler başka kişilerle sürüyor: (1, 7) artık (2, 4) ile.
        ev, rows = clip(10, {(1, 7): ((-1, 0), 0), (2, 3): ((-1, 0), 0)})
        for f in range(11, 21):
            ev.add(f, {1: [person(1, 7, (1, 0), look=1)], 2: [person(2, 4, (1, 0), look=1)]})
        rows = pd.concat([rows, pd.DataFrame([(f, c, l) for f in range(11, 21) for c, l in ((1, 7), (2, 4))],
                                             columns=["frame", "camera", "local_id"])], ignore_index=True)
        gid, report = ti.assign(rows, ev, MODEL, scene_cuts=[11])
        before = set(gid[(rows.camera == 1) & (rows.local_id == 7) & (rows.frame < 11)])
        after = set(gid[(rows.camera == 1) & (rows.local_id == 7) & (rows.frame >= 11)])
        self.assertEqual(before, set(gid[(rows.camera == 2) & (rows.local_id == 3)]))
        self.assertEqual(after, set(gid[(rows.camera == 2) & (rows.local_id == 4)]))
        self.assertNotEqual(before, after)
        self.assertEqual(report["scene_cuts"], [11])

    def test_a_missing_table_is_not_a_contradiction(self):
        ev = ti.Evidence([1, 2], P)
        ev.add(1, {1: [person(1, 7, (0, 0), "Sitting", table=3)], 2: [person(2, 3, (0, 0), "Sitting", table=None)]})
        self.assertNotEqual(ev.rows[0][0][5], -1)
        ev.add(2, {1: [person(1, 7, (0, 0), "Sitting", table=3)], 2: [person(2, 3, (0, 0), "Sitting", table=4)]})
        self.assertEqual(ev.rows[1][0][5], -1)

    def test_a_contradiction_from_a_box_cut_by_the_image_border_does_not_count(self):
        self.assertTrue(ti.at_border([500, 700, 900, 1080], (1920, 1080)))
        self.assertFalse(ti.at_border([500, 300, 900, 1000], (1920, 1080)))
        ev = ti.Evidence([1, 2], P)
        for f in range(1, 6):   # iki kamera iki farklı yerde görüyor: 3B çelişki
            ev.add(f, {1: [person(1, 7, (0, 0))], 2: [replace(person(2, 3, (2, 0)), cut=True)]})
        feats, _ = ti.pair_features(ev)
        self.assertEqual(feats[((1, 7, 0), (2, 3, 0))][0][1], 0.0)
        ev.rows[0][:, 7] = 0
        feats, _ = ti.pair_features(ev)
        self.assertGreater(feats[((1, 7, 0), (2, 3, 0))][0][1], 0.0)

    def test_a_track_that_changes_appearance_is_split(self):
        # Yerel iz (1, 7) 11. karede görünüşü de yeri de başka birine geçiyor; sahne kesmesi yok.
        ev, rows = clip(10, {(1, 7): ((-1, 0), 0), (2, 3): ((-1, 0), 0)})
        for f in range(11, 21):
            ev.add(f, {1: [person(1, 7, (1, 0), look=1)], 2: [person(2, 4, (1, 0), look=1)]})
        rows = pd.concat([rows, pd.DataFrame([(f, c, l) for f in range(11, 21) for c, l in ((1, 7), (2, 4))],
                                             columns=["frame", "camera", "local_id"])], ignore_index=True)
        self.assertEqual(ti.appearance_cuts(ev)[(1, 7)][0], 11)
        gid, report = ti.assign(rows, ev, MODEL)
        before = set(gid[(rows.camera == 1) & (rows.local_id == 7) & (rows.frame < 11)])
        after = set(gid[(rows.camera == 1) & (rows.local_id == 7) & (rows.frame >= 11)])
        self.assertEqual(before, set(gid[(rows.camera == 2) & (rows.local_id == 3)]))
        self.assertEqual(after, set(gid[(rows.camera == 2) & (rows.local_id == 4)]))
        self.assertGreater(report["appearance_cuts"], 0)

    def test_a_short_lone_piece_rejoins_its_track_unless_a_hard_cut_separates_them(self):
        frames = {(1, 1, 0): set(range(10)), (1, 1, 1): {10, 11}, (2, 5, 0): set(range(10))}
        clusters = [{(1, 1, 0), (2, 5, 0)}, {(1, 1, 1)}]
        self.assertEqual(len(ti.absorb(clusters, frames, set(), {(1, 1): [10]}, {})), 1)
        self.assertEqual(len(ti.absorb(clusters, frames, set(), {(1, 1): [10]}, {(1, 1): [10]})), 2)
        long = {**frames, (1, 1, 1): set(range(10, 40))}
        self.assertEqual(len(ti.absorb(clusters, long, set(), {(1, 1): [10]}, {})), 2)

    def test_pieces_of_a_split_track_are_tied_unless_a_hard_cut_separates_them(self):
        frames = {(1, 1, 0): set(range(10)), (1, 1, 1): set(range(10, 20)), (1, 1, 2): set(range(20, 30))}
        cuts = {(1, 1): [10, 20]}
        self.assertEqual(set(ti.continuity_edges(frames, cuts, {})), {((1, 1, 0), (1, 1, 1)), ((1, 1, 1), (1, 1, 2))})
        self.assertEqual(set(ti.continuity_edges(frames, cuts, {(1, 1): [20]})), {((1, 1, 0), (1, 1, 1))})

    def test_ambiguous_agreements_are_downweighted_by_multiplicity_squared(self):
        # kare, kamera a, yerel a, kamera b, yerel b, sonuç, ağırlık, kenar: cam1 L7 cam2'de hem L3 hem L4 ile uyumlu.
        rows = np.array([
            [1, 1, 7, 2, 3, 1, 1, 0, 0.01, 0, 0, 1.4],
            [1, 1, 7, 2, 4, 1, 1, 0, 0.01, 0, 0, 1.4],
            [1, 1, 8, 2, 5, 1, 1, 0, 0.01, 1, 0, 1.4],
            [1, 1, 8, 2, 3, -1, 1, 0, 0.50, 0, 0, 1.4],
        ], float)
        np.testing.assert_array_equal(ti.agreement_multiplicity(rows), [2, 2, 1, 0])
        ev = ti.Evidence([1, 2], P)
        ev.rows = [rows]
        feats, _ = ti.pair_features(ev)
        # Belirsiz çift (k=2) 1 / 2^2 = 0.25 ağırlık alır; tekil çift (k=1) tam 1.0 alır.
        self.assertAlmostEqual(feats[((1, 7, 0), (2, 3, 0))][0][0], 0.25)
        self.assertAlmostEqual(feats[((1, 8, 0), (2, 5, 0))][0][0], 1.0)

    def test_a_short_lone_track_joins_the_cluster_it_agrees_with(self):
        frames = {(1, 1, 0): set(range(20)), (2, 1, 0): set(range(20)), (2, 9, 0): {5, 6}}
        feats = {((1, 1, 0), (2, 9, 0)): (np.array([1., 0, .9, 0, np.log(2)]), 2)}
        clusters = ti.attach_short([{(1, 1, 0), (2, 1, 0)}, {(2, 9, 0)}], frames, set(), feats, MODEL)
        self.assertEqual(len(clusters), 1)
        banned = ti.attach_short([{(1, 1, 0), (2, 1, 0)}, {(2, 9, 0)}], frames, {((2, 1, 0), (2, 9, 0))}, feats, MODEL)
        self.assertEqual(len(banned), 2)

    def test_local_search_moves_a_node_to_the_cluster_it_belongs_to(self):
        a, b, c, d = (1, 1, 0), (2, 1, 0), (1, 2, 0), (2, 2, 0)
        weights = {(a, b): 5.0, (c, d): 5.0, (a, c): -3.0, (a, d): -3.0, (b, c): -3.0, (b, d): -3.0}
        out = ti.refine([{a, c}, {b, d}], weights, set())   # doğrusu {a, b}, {c, d}
        self.assertEqual(sorted(map(sorted, out)), sorted(map(sorted, [{a, b}, {c, d}])))

    def test_two_halves_of_a_person_merge_once_the_blocking_box_moves_out(self):
        # (1,1) ve (2,1) aynı kişi; (1,9) iki kişiyi içeren kutu: (1,1) ile aynı kamerada birlikte görülüyor (yasak).
        a, b, x, y = (1, 1, 0), (2, 1, 0), (1, 9, 0), (2, 7, 0)
        weights = {(a, b): 6.0, (x, b): 1.0, (x, y): 4.0}
        cannot = {(a, x)}
        out = ti.merge_blocked([{a}, {b, x}, {y}], weights, cannot)
        self.assertEqual(sorted(map(sorted, out)), sorted(map(sorted, [{a, b}, {x, y}])))

    def test_an_evidence_less_piece_returns_to_its_track(self):
        frames = {(1, 1, 0): set(range(10)), (1, 1, 1): set(range(10, 20)), (2, 1, 0): set(range(20)),
                  (2, 5, 0): set(range(20))}
        clusters = [{(1, 1, 0), (2, 1, 0)}, {(1, 1, 1), (2, 5, 0)}]
        out = ti.rejoin_blind(clusters, frames, set(), {(1, 1): [10]}, {}, {(1, 1, 1)})
        self.assertIn({(1, 1, 0), (1, 1, 1), (2, 1, 0)}, [set(s) for s in out])

    def test_the_evidence_survives_a_save(self):
        ev, rows = clip(5, {(1, 7): ((0, 0), 0), (2, 3): ((0, 0), 0)})
        ev.lens = {1: -0.33, 2: -0.31}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            saved = ev.save(folder / "evidence.npz")
            self.assertEqual(saved.suffix, ".npz")
            self.assertTrue((folder / "evidence_meta.json").is_file())
            again = ti.Evidence.load_run(folder)
            self.assertAlmostEqual(again.lens[1], -0.33)
            self.assertAlmostEqual(again.lens[2], -0.31)
            # Loaded Evidence remains appendable without AttributeError.
            again.add(6, {1: [person(1, 7, (0, 0), look=0)], 2: []})
            self.assertEqual(len(again.observations()[0]), len(ev.observations()[0]) + 1)
        a, _ = ti.pair_features(ev)
        # Re-load cleanly before comparing feature parity.
        with tempfile.TemporaryDirectory() as tmp:
            p = ev.save(Path(tmp) / "evidence.npz")
            b, _ = ti.pair_features(ti.Evidence.load(p))
        self.assertEqual(a.keys(), b.keys())
        for k in a:
            np.testing.assert_allclose(a[k][0], b[k][0])

    def test_observations_does_not_block_subsequent_add(self):
        ev = ti.Evidence([1, 2], P)
        ev.add(1, {1: [person(1, 1, (0, 0))], 2: []})
        obs1, _, _ = ev.observations()
        self.assertEqual(len(obs1), 1)
        ev.add(2, {1: [person(1, 1, (0, 0))], 2: []})
        obs2, _, _ = ev.observations()
        self.assertEqual(len(obs2), 2)

    def test_merge_blocked_never_decreases_objective(self):
        a, b, x1, x2, c = (1, 1, 0), (2, 1, 0), (1, 10, 0), (1, 11, 0), (2, 9, 0)
        w = {(a, b): 1.0, (a, x1): 4.0, (a, x2): 4.0, (x1, x2): -6.0, (x1, c): 1.0, (x2, c): 1.0, (a, c): -5.0}
        cl = [{a, x1, x2}, {b}, {c}]
        before = ti.objective(cl, w)
        out = ti.merge_blocked(cl, w, {(x1, b), (x2, b)})
        self.assertGreaterEqual(ti.objective(out, w), before)

    def test_exact_multicut_and_bound_handle_empty_edges(self):
        clusters, status = ti.exact_multicut([(1, 1, 0)], {}, set())
        self.assertEqual(status, "optimal")
        self.assertEqual(clusters, [{(1, 1, 0)}])
        bound, n_cyc = ti.multicut_bound([(1, 1, 0)], {}, set())
        self.assertEqual((bound, n_cyc), (0.0, 0))

    def test_end_looks_applies_camera_normalizer_when_enabled(self):
        ev = ti.Evidence([1, 2], P)
        tint = np.full(8, 0.8)
        for f in range(1, 12):
            o1 = person(1, 1, (-1, 0), look=0); o1.embedding = o1.embedding + tint
            o2 = person(1, 2, (1, 0), look=1); o2.embedding = o2.embedding + tint
            ev.add(f, {1: [o1, o2], 2: []})
        cfg = replace(ti.ClusterConfig.from_globals(), app_cam_norm=True)
        looks = ti._end_looks(ev, ti.node_of({}), {(1, 1, 0): set(range(1, 12)), (1, 2, 0): set(range(1, 12))}, cfg)
        # After subtracting shared camera tint, orthogonal identities have negative cosine.
        self.assertLess(float(looks[(1, 1, 0)][1] @ looks[(1, 2, 0)][0]), 0.0)

    def test_temporary_occlusion_is_not_split_by_persistent_filter(self):
        e0, e1 = np.eye(8)[0], np.eye(8)[1]
        clean = [(f, e0) for f in range(1, 10)] + [(f, e0) for f in range(13, 22)]
        self.assertEqual(ti._persistent([10, 11], clean), [])
        clean_changed = [(f, e0) for f in range(1, 10)] + [(f, e1) for f in range(13, 22)]
        self.assertEqual(ti._persistent([10, 11], clean_changed), [10, 11])

    def test_swap_and_takeover_appearance_cuts(self):
        # Takeover: track (1, 1) ends at frame 10 with look 0; track (1, 2) switches from look 1 to look 0 at frame 11.
        ev = ti.Evidence([1, 2], P)
        for f in range(1, 11):
            ev.add(f, {1: [person(1, 1, (-1, 0), look=0), person(1, 2, (1, 0), look=1)], 2: []})
        for f in range(11, 21):
            ev.add(f, {1: [person(1, 2, (1, 0), look=0)], 2: []})
        cuts = ti.appearance_cuts(ev)
        self.assertIn(11, cuts.get((1, 2), []))

        # Swap: track (1, 1) has strong cut at frame 11; track (1, 2) shifts gently (0.62 <= cos < 0.80) at frame 11.
        # Without SWAP_COS, track (1, 2) is not cut; with SWAP_COS, track (1, 1)'s cut triggers a cut on (1, 2) at 11.
        ev2 = ti.Evidence([1, 2], P)
        e0, e1 = np.eye(8)[0], np.eye(8)[1]
        mild = 0.72 * e1 + 0.69 * e0
        mild = mild / np.linalg.norm(mild)
        for f in range(1, 11):
            ev2.add(f, {1: [person(1, 1, (-1, 0), look=0), person(1, 2, (1, 0), look=1)], 2: []})
        for f in range(11, 21):
            o2 = person(1, 2, (1, 0), look=0)
            o2.embedding = mild
            ev2.add(f, {1: [person(1, 1, (-1, 0), look=1), o2], 2: []})
        no_swap = ti.appearance_cuts(ev2, cfg=ti.ClusterConfig(swap_cos=None))
        self.assertNotIn((1, 2), no_swap)
        cuts2 = ti.appearance_cuts(ev2)
        self.assertIn(11, cuts2.get((1, 2), []))

    def test_resolve_duplicates_falls_back_to_no_id_without_positive_alt(self):
        a, b = (1, 1, 0), (1, 2, 0)
        rows = pd.DataFrame([(f, 1, 1) for f in range(1, 11)] + [(10, 1, 2)],
                            columns=["frame", "camera", "local_id"])
        keys = [a] * 10 + [b]
        gid = np.ones(len(rows), int)
        out, changed = ti.resolve_duplicates(keys, rows, gid, [{a, b}], {})
        self.assertEqual(changed, 1)
        self.assertEqual(out[10], ti.NO_ID)


if __name__ == "__main__":
    unittest.main()
