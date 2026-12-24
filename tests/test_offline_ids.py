import unittest

import pandas as pd

from cafe.core.multicam.offline_ids import correct, id_changes


def rows(*tracks):
    """tracks: (camera, local id, [(first frame, last frame, gid), ...])"""
    out = [(f, cam, local, gid) for cam, local, spans in tracks for a, b, gid in spans for f in range(a, b + 1)]
    return pd.DataFrame(out, columns=["frame", "camera", "local_id", "gid"])


def gids(table, corrected, cam, local):
    return list(corrected[(table.camera == cam) & (table.local_id == local)].unique())


class OfflineIdTests(unittest.TestCase):
    def test_a_merge_applies_from_the_start(self):
        t = rows((13, 2, [(1, 50, 2)]), (14, 5, [(1, 50, 12)]))
        corrected, _ = correct(t, [dict(frame=40, kept=12, dropped=2)], [], fps=5)
        self.assertEqual(set(corrected), {12})

    def test_a_merge_chain_resolves_to_the_last_survivor(self):
        t = rows((13, 2, [(1, 10, 2)]))
        corrected, _ = correct(t, [dict(frame=5, kept=3, dropped=2), dict(frame=8, kept=7, dropped=3)], [], fps=5)
        self.assertEqual(set(corrected), {7})

    def test_a_slice_inside_one_local_track_returns_to_its_id(self):
        # cam14 L5: G12, then G7 while someone walks past, then G12 again; G7 is someone else seen by cam13.
        t = rows((14, 5, [(1, 242, 12), (247, 325, 7), (326, 599, 12)]), (13, 7, [(1, 599, 7)]))
        corrected, report = correct(t, [], [], fps=5)
        self.assertEqual(gids(t, corrected, 14, 5), [12])
        self.assertEqual(gids(t, corrected, 13, 7), [7])
        self.assertEqual(report["fills"][0], dict(camera=14, local_id=5, first_frame=247, last_frame=325, old=7, new=12))
        self.assertEqual((id_changes(t, t.gid), id_changes(t, corrected)), (2, 0))

    def test_a_long_slice_is_kept(self):
        t = rows((14, 5, [(1, 100, 12), (101, 400, 7), (401, 500, 12)]))
        corrected, _ = correct(t, [], [], fps=5, max_fill_sec=30)
        self.assertEqual(sorted(gids(t, corrected, 14, 5)), [7, 12])

    def test_a_slice_is_kept_when_the_id_is_on_another_local_track_of_that_camera(self):
        # While L5 showed G7, the camera saw G12 on L9: L5 really was someone else then.
        t = rows((14, 5, [(1, 50, 12), (51, 80, 7), (81, 120, 12)]), (14, 9, [(60, 70, 12)]))
        corrected, _ = correct(t, [], [], fps=5)
        self.assertEqual(sorted(gids(t, corrected, 14, 5)), [7, 12])

    def test_a_slice_only_at_the_start_or_end_is_not_filled(self):
        t = rows((14, 5, [(1, 10, 3), (11, 100, 12)]))
        corrected, _ = correct(t, [], [], fps=5)
        self.assertEqual(sorted(gids(t, corrected, 14, 5)), [3, 12])

    def test_queue_relabels_apply_from_leaving_the_queue(self):
        # The tracker rebinds local 2 to G9 at frame 25; the person had left the queue at frame 20.
        t = rows((15, 2, [(1, 24, 4), (25, 30, 9)]))
        relabel = dict(frame=25, since=20, camera=15, local_id=2, old=4, new=9)
        corrected, _ = correct(t, [], [relabel], fps=5)
        self.assertEqual(list(corrected[t.frame < 20].unique()), [4])
        self.assertEqual(list(corrected[t.frame >= 20].unique()), [9])

    def test_a_queue_relabel_is_never_filled_back(self):
        t = rows((15, 2, [(1, 30, 4)]))
        relabel = dict(frame=25, since=20, camera=15, local_id=2, old=4, new=9)
        corrected, report = correct(t, [], [relabel], fps=5)
        self.assertEqual(list(corrected[(t.frame >= 20) & (t.frame < 25)].unique()), [9])
        self.assertEqual(report["fills"], [])

    def test_filled_boxes_counts_actual_rows_with_frame_gaps(self):
        t = pd.DataFrame([(1, 14, 5, 1), (2, 14, 5, 1), (10, 14, 5, 2), (15, 14, 5, 2), (20, 14, 5, 1), (21, 14, 5, 1)],
                         columns=["frame", "camera", "local_id", "gid"])
        corrected, report = correct(t, [], [], fps=5)
        self.assertEqual(report["filled_boxes"], int((corrected != t.gid).sum()))
        self.assertEqual(report["filled_boxes"], 2)

    def test_chained_relabels_apply_sequentially(self):
        t = pd.DataFrame([(f, 15, 2, 1 if f < 20 else 2) for f in range(1, 31)],
                         columns=["frame", "camera", "local_id", "gid"])
        relabels = [
            dict(frame=20, since=10, camera=15, local_id=2, old=1, new=2),
            dict(frame=30, since=10, camera=15, local_id=2, old=2, new=3),
        ]
        corrected, _ = correct(t, [], relabels, fps=5)
        self.assertEqual(set(corrected[(t.frame >= 10) & (t.frame < 20)]), {3})


if __name__ == "__main__":
    unittest.main()
