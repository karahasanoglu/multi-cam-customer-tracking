import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cafe.multicam import table_stats

COLS = ["frame", "time_sec", "camera", "local_id", "global_id", "local_table", "shared_table",
        "status", "posture", "zone", "x1", "y1", "x2", "y2"]


def _write_tracks(folder, rows):
    pd.DataFrame(rows, columns=COLS).to_csv(folder / "tracks.csv", index=False)


class TableStatsTests(unittest.TestCase):
    def test_groups_by_shared_table_when_camera_local_tables_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = [
                [f, round((f - 1) / 5.0, 3), c, 1, 1, lt, 5, "confirmed", "Sitting", "", 0, 0, 50, 100]
                for f in range(1, 41)
                for c, lt in ((13, 2), (14, 1), (15, 5))
            ]
            _write_tracks(d, rows)
            table_stats.compute(d)
            ot = pd.read_csv(d / "stats" / "oturuslar.csv")
            ms = pd.read_csv(d / "stats" / "masalar.csv")
            self.assertEqual(ot.masa.tolist(), [5])
            self.assertEqual(ms.masa.tolist(), [5])
            self.assertEqual(int(ms.farkli_kisi.iloc[0]), 1)

    def test_occupancy_ratio_never_exceeds_one_due_to_rounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = [
                [f, round((f - 1) * 0.202, 3), c, 1, 1, 1, 1, "confirmed", "Sitting", "", 0, 0, 50, 100]
                for f in range(1, 27)
                for c in (15, 16)
            ]
            _write_tracks(d, rows)
            table_stats.compute(d)
            ms = pd.read_csv(d / "stats" / "masalar.csv")
            self.assertTrue((ms.dolu_orani >= 0.0).all() and (ms.dolu_orani <= 1.0).all())

    def test_zero_duration_rejected_session_is_removed_without_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = [
                [1, 0.0, 15, 1, 1, 1, 1, "single", "Sitting", "", 0, 0, 50, 100],
                [2, 0.0, 15, 1, 1, "", "", "single", "Standing", "", 0, 0, 50, 100],
            ] + [
                [f, round((f - 2) * 0.2, 3), 15, 1, 1, "", "", "single", "Standing", "", 0, 0, 50, 100]
                for f in range(3, 41)
            ]
            _write_tracks(d, rows)
            table_stats.compute(d, min_sit=5.0)
            ot = pd.read_csv(d / "stats" / "oturuslar.csv")
            ms = pd.read_csv(d / "stats" / "masalar.csv")
            self.assertEqual(len(ot), 0)
            self.assertEqual(float(ms.dolu_sn.iloc[0]), 0.0)
            self.assertEqual(int(ms.en_cok_kisi.iloc[0]), 0)
            self.assertTrue(pd.notna(ms.ort_kisi_dolu_iken.iloc[0]))
            self.assertEqual(float(ms.ort_kisi_dolu_iken.iloc[0]), 0.0)

    def test_empty_or_unassigned_tracks_do_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_tracks(d, [])
            ozet = table_stats.compute(d)
            self.assertTrue(ozet.is_file())
            self.assertTrue(pd.read_csv(d / "stats" / "masalar.csv").empty)
            self.assertTrue(pd.read_csv(d / "stats" / "oturuslar.csv").empty)
            self.assertTrue(pd.read_csv(d / "stats" / "kuyruk.csv").empty)

            # All rows with empty global_id (NO_ID)
            _write_tracks(d, [[1, 0.0, 15, 1, "", "", "", "", "Standing", "queue", 0, 0, 50, 100]])
            ozet2 = table_stats.compute(d)
            self.assertTrue(ozet2.is_file())
            self.assertTrue(pd.read_csv(d / "stats" / "kuyruk.csv").empty)

    def test_majority_sitting_and_person_frame_queue_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Person 1: cam13 Sitting (no table polygon), cam14 Sitting (no table), cam15 Standing (table 3) ->
            # majority Sitting (2 vs 1), views=2 >= 2 (confirm for 3 cams), assigned shared_table=3.
            # Person 2: standing in queue on cam13, but assigned to table 4 on cam14 -> must NOT count as queueing.
            rows = []
            for f in range(1, 36):
                t = round((f - 1) * 0.2, 3)
                rows += [
                    [f, t, 13, 1, 1, "", "", "confirmed", "Sitting", "", 0, 0, 50, 100],
                    [f, t, 14, 1, 1, "", "", "confirmed", "Sitting", "", 0, 0, 50, 100],
                    [f, t, 15, 1, 1, 1, 3, "confirmed", "Standing", "", 0, 0, 50, 100],
                    [f, t, 13, 2, 2, "", "", "confirmed", "Standing", "queue", 0, 0, 50, 100],
                    [f, t, 14, 2, 2, 4, 4, "confirmed", "Standing", "", 0, 0, 50, 100],
                    [f, t, 15, 2, 2, "", "", "confirmed", "Standing", "", 0, 0, 50, 100],
                ]
            _write_tracks(d, rows)
            table_stats.compute(d, min_sit=5.0, min_wait=3.0)
            ot = pd.read_csv(d / "stats" / "oturuslar.csv")
            kq = pd.read_csv(d / "stats" / "kuyruk.csv")
            self.assertEqual(ot.masa.tolist(), [3])
            self.assertEqual(ot.global_id.tolist(), [1])
            self.assertEqual(len(kq), 0)


if __name__ == "__main__":
    unittest.main()
