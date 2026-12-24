import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cafe.core.multicam import table_stats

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

class BridgeSeatsTests(unittest.TestCase):
    def frames(self, last):
        """Kişi 1 masa 5'te; 20-39. karelerde yalnız cam13 oturur görüyor, iki kamera ayakta diyor."""
        rows = []
        for f in range(1, last + 1):
            hidden = 20 <= f < 40
            for cam in (13, 14, 16):
                stands = hidden and cam != 13
                rows.append(dict(frame=f, camera=cam, global_id=1, shared_table=5., posture="Standing" if stands else "Sitting",
                                 sit_votes=-1 if hidden else 3))
        return pd.DataFrame(rows)

    def test_person_who_never_left_stays_seated(self):
        t = table_stats.bridge_seats(self.frames(60), "shared_table")
        self.assertTrue((t.sit_votes >= 0).all())

    def test_seating_is_not_extended_when_the_person_does_not_sit_again(self):
        t = table_stats.bridge_seats(self.frames(39), "shared_table")
        self.assertEqual(sorted(t[t.sit_votes < 0].frame.unique()), list(range(20, 40)))


if __name__ == "__main__":
    unittest.main()
