import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from global_ids import Tracklet, cluster_tracklets


def track(cam, local, start, end, feature, table=None):
    f = np.asarray(feature, dtype=float)
    tables = {int(t): table for t in range(start, end)} if table else {}
    return Tracklet(cam, local, np.arange(start, end), f / np.linalg.norm(f), tables)


def ids(tracklets, must_link=(), min_sim=.5, min_overlap=3):
    return cluster_tracklets(tracklets, list(must_link), min_sim, min_overlap)


class ClusterTests(unittest.TestCase):
    def test_similar_tracks_seen_together_in_two_cameras_merge(self):
        out = ids([track(13, 1, 0, 20, [1, 0]), track(15, 4, 10, 30, [.99, .1])])
        self.assertEqual(out[(13, 1)], out[(15, 4)])

    def test_cross_camera_tracks_never_seen_together_stay_apart(self):
        out = ids([track(13, 1, 0, 10, [1, 0]), track(15, 4, 20, 30, [1, 0])])
        self.assertNotEqual(out[(13, 1)], out[(15, 4)])

    def test_same_camera_tracks_overlapping_in_time_never_merge(self):
        out = ids([track(13, 1, 0, 20, [1, 0]), track(13, 2, 10, 30, [1, 0])])
        self.assertNotEqual(out[(13, 1)], out[(13, 2)])

    def test_same_camera_fragments_can_merge(self):
        out = ids([track(13, 1, 0, 10, [1, 0]), track(13, 2, 15, 30, [1, 0])])
        self.assertEqual(out[(13, 1)], out[(13, 2)])

    def test_must_link_is_kept_even_when_appearance_differs(self):
        out = ids([track(15, 1, 0, 20, [1, 0]), track(16, 7, 0, 20, [0, 1])], must_link=[((15, 1), (16, 7))])
        self.assertEqual(out[(15, 1)], out[(16, 7)])

    def test_must_links_never_join_overlapping_tracks_of_one_camera(self):
        # A geometric matcher may hand one G from track 8 to track 15 of the same camera while 8 is still visible.
        tracklets = [track(15, 8, 0, 100, [1, 0]), track(15, 15, 60, 100, [1, 0]), track(16, 4, 0, 100, [1, 0])]
        out = ids(tracklets, must_link=[((15, 8), (16, 4)), ((15, 15), (16, 4))])
        self.assertNotEqual(out[(15, 8)], out[(15, 15)])
        self.assertEqual(out[(15, 8)], out[(16, 4)])

    def test_tracks_seated_at_different_shared_tables_never_merge(self):
        out = ids([track(13, 1, 0, 30, [1, 0], table=2), track(15, 4, 0, 30, [1, 0], table=3)])
        self.assertNotEqual(out[(13, 1)], out[(15, 4)])

    def test_tracks_at_the_same_shared_table_still_merge(self):
        out = ids([track(13, 1, 0, 30, [1, 0], table=2), track(15, 4, 0, 30, [.98, .2], table=2)])
        self.assertEqual(out[(13, 1)], out[(15, 4)])

    def test_same_camera_fragments_too_far_apart_never_merge(self):
        a = Tracklet(13, 1, np.arange(0, 10), np.array([1., 0]), boxes={9: (0, 0, 100, 200)})
        b = Tracklet(13, 2, np.arange(11, 20), np.array([1., 0]), boxes={11: (1000, 0, 1100, 200)})
        out = ids([a, b])
        self.assertNotEqual(out[(13, 1)], out[(13, 2)])

    def test_same_camera_fragments_within_speed_merge(self):
        a = Tracklet(13, 1, np.arange(0, 10), np.array([1., 0]), boxes={9: (0, 0, 100, 200)})
        b = Tracklet(13, 2, np.arange(11, 20), np.array([1., 0]), boxes={11: (60, 0, 160, 200)})
        out = ids([a, b])
        self.assertEqual(out[(13, 1)], out[(13, 2)])

    def test_gallery_similarity_uses_best_pairs(self):
        u, v = np.array([1., 0]), np.array([0., 1])
        mean_b = (u + 2 * v) / np.linalg.norm(u + 2 * v)
        a = Tracklet(13, 1, np.arange(0, 20), u, gallery=np.stack([u, u, u]))
        b = Tracklet(15, 4, np.arange(0, 20), mean_b, gallery=np.stack([u, v, v]))
        self.assertNotEqual(*[cluster_tracklets([a, b], [], .5, 3)[k] for k in ((13, 1), (15, 4))])
        out = cluster_tracklets([a, b], [], .5, 3, similarity="gallery")
        self.assertEqual(out[(13, 1)], out[(15, 4)])

    def test_far_apart_on_plan_never_merge(self):
        a = Tracklet(13, 1, np.arange(0, 20), np.array([1., 0]), positions={f: (0.0, 0.0) for f in range(20)})
        b = Tracklet(15, 4, np.arange(0, 20), np.array([1., 0]), positions={f: (3.0, 0.0) for f in range(20)})
        out = cluster_tracklets([a, b], [], .5, 3, max_dist=1.5)
        self.assertNotEqual(out[(13, 1)], out[(15, 4)])

    def test_close_on_plan_still_merge(self):
        a = Tracklet(13, 1, np.arange(0, 20), np.array([1., 0]), positions={f: (0.0, 0.0) for f in range(20)})
        b = Tracklet(15, 4, np.arange(0, 20), np.array([1., 0]), positions={f: (0.4, 0.0) for f in range(20)})
        out = cluster_tracklets([a, b], [], .5, 3, max_dist=1.5)
        self.assertEqual(out[(13, 1)], out[(15, 4)])

    def test_too_few_position_frames_ignore_rule(self):
        a = Tracklet(13, 1, np.arange(0, 20), np.array([1., 0]), positions={f: (0.0, 0.0) for f in range(3)})
        b = Tracklet(15, 4, np.arange(0, 20), np.array([1., 0]), positions={f: (3.0, 0.0) for f in range(3)})
        out = cluster_tracklets([a, b], [], .5, 3, max_dist=1.5)
        self.assertEqual(out[(13, 1)], out[(15, 4)])

    def test_dissimilar_tracks_stay_apart(self):
        out = ids([track(13, 1, 0, 20, [1, 0]), track(15, 4, 0, 20, [0, 1])])
        self.assertNotEqual(out[(13, 1)], out[(15, 4)])

    def test_average_linkage_prefers_the_more_similar_candidate(self):
        tracklets = [track(13, 1, 0, 30, [1, 0, 0]), track(14, 2, 0, 30, [1, 0, 0]),
                     track(15, 3, 0, 30, [.9, .44, 0]), track(15, 4, 0, 30, [.8, 0, .6])]
        out = ids(tracklets)
        self.assertEqual(out[(13, 1)], out[(15, 3)])
        self.assertNotEqual(out[(13, 1)], out[(15, 4)])

    def test_every_track_gets_an_id_and_no_camera_frame_repeats_one(self):
        rng = np.random.default_rng(0)
        tracklets = []
        for cam in (13, 14, 15, 16):
            for local in range(1, 9):
                start = int(rng.integers(0, 250))
                tracklets.append(track(cam, local, start, start + int(rng.integers(5, 60)), rng.normal(size=8)))
        out = ids(tracklets, min_sim=-1.0, min_overlap=1)
        self.assertEqual(len(out), len(tracklets))
        seen = {}
        for t in tracklets:
            for f in t.frames:
                key = (t.cam, int(f), out[(t.cam, t.local_id)])
                self.assertNotIn(key, seen, f"{key} {seen.get(key)} {t.local_id}")
                seen[key] = t.local_id


class BuildTests(unittest.TestCase):
    def test_small_tracks_are_left_out_of_clustering(self):
        from run_global_ids import build_tracklets
        def rec(h):
            return {"frames": list(range(1, 11)), "good": [np.ones(4)] * 10, "all": [np.ones(4)] * 10,
                    "heights": [h] * 10, "tables": [None] * 10}
        out = build_tracklets({(13, 1): rec(300), (13, 2): rec(90)}, {}, 3, min_height=150, table_map={})
        self.assertEqual([(t.cam, t.local_id) for t in out], [(13, 1)])

    def test_local_tables_become_shared_tables(self):
        from run_global_ids import build_tracklets
        rec = {"frames": [1, 2, 3], "good": [np.ones(4)] * 3, "all": [np.ones(4)] * 3, "heights": [300] * 3,
               "tables": [None, 4, 4]}
        out = build_tracklets({(13, 1): rec}, {}, 3, min_height=150, table_map={13: {4: 1}})
        self.assertEqual(out[0].tables, {2: 1, 3: 1})


class FrameIdTests(unittest.TestCase):
    def test_alias_collision_in_one_frame_keeps_the_original_id_only(self):
        from run_global_ids import frame_ids
        alias = {(13, 18): (13, 8)}
        gid = {(13, 8): 5, (13, 2): 7}
        self.assertEqual(frame_ids([(18, None), (8, None), (2, None)], 13, alias, gid), [None, 5, 7])
        self.assertEqual(frame_ids([(18, None), (2, None)], 13, alias, gid), [5, 7])


if __name__ == "__main__":
    unittest.main()
