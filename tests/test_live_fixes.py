"""Canlı sayfa: elle numara düzeltmeleri, kalıcı personel etiketi ve masasının yanında duran kişinin kuyruk sayılmaması."""
import json
import unittest

import numpy as np
import pandas as pd

from cafe.analysis import live_direct
from cafe.analysis.live_direct import STAFF_EVERY, STAFF_SURE, DirectView, StaffLooks
from cafe.core.multicam import staff, table_stats


class FixTests(unittest.TestCase):
    def test_number_changes_only_in_its_camera_and_frames(self):
        v = DirectView(fixes=[{"eski": 5, "yeni": 2, "kamera": 1, "kare": [2, 3]}])
        for f in range(1, 5):
            v.update(f, [5, 5], {}, [False, False], [1, 2])
        self.assertEqual([v(i, 1 + i % 2, 0, 0) for i in range(8)], [5, 5, 2, 5, 2, 5, 5, 5])
        self.assertEqual(v.lookup(2, 1, 0, 0)[1], "corrected")
        self.assertEqual(v.original(2), 5)

    def test_swap_is_done_in_one_pass_and_survives_a_merge(self):
        v = DirectView(fixes=[{"eski": 5, "yeni": 2}, {"eski": 2, "yeni": 5}])
        v.update(1, [5, 2], {2: 9}, [False, False], [1, 1])
        self.assertEqual([v(0, 1, 0, 0), v(1, 1, 0, 0)], [2, 5])

    @unittest.skipUnless(live_direct.FIXES.is_file(), "duzeltmeler.json yalnız yerelde")
    def test_list_file_is_valid(self):
        for rules in json.loads(live_direct.FIXES.read_text(encoding="utf-8")).values():
            for r in rules:
                self.assertLessEqual(set(r), {"eski", "yeni", "kamera", "kare"})
                self.assertNotEqual(r["eski"], r["yeni"])
                self.assertLessEqual(*r.get("kare", (0, 1)))
        self.assertEqual(live_direct.load_fixes("yok"), [])


class SureStaffTests(unittest.TestCase):
    def looks(self, like, unlike):
        me, other = np.eye(4)[0], np.eye(4)[1]
        s = StaffLooks({"people": [{"name": "bar", "samples": [{"1": me.tolist()}]}], "threshold": .8})
        for f in range(1, STAFF_EVERY * (like + unlike) + 1):
            s.waiting[f] = [(0, 1, me if f <= STAFF_EVERY * like else 30 * other)]
            s.sums[7, 1][1] = s.sums[7, 1][1] if f <= STAFF_EVERY * like else other * 1000
            found = s.number(f, [7], {})
        return found

    def test_recognised_staff_stays_staff(self):
        self.assertGreater(staff.MIN_CLEAN, 0)
        self.assertEqual(self.looks(STAFF_SURE + 2, 40), {7})

    def test_a_few_early_hits_are_not_enough(self):
        self.assertEqual(self.looks(3, 40), set())


class QueueNextToTableTests(unittest.TestCase):
    def sessions(self, tables, zones):
        rows = [dict(frame=f, global_id=4, camera=c, posture="Standing", local_table=tables[c], shared_table=None, sit_votes=-1,
                     zone=zones[c], x1=100, y1=100, x2=200, y2=400) for f in range(1, 101) for c in range(4)]
        t = pd.DataFrame(rows)
        times = pd.Series(np.arange(100) / 5, index=range(1, 101))
        return table_stats.queue_sessions(t, pd.Series(.2, index=times.index), times, 0., 20., 9., True)[1]

    def test_person_beside_a_table_seen_in_the_zone_by_one_camera(self):
        self.assertEqual(self.sessions([4., None, None, None], ["queue", None, None, None]), [])

    def test_half_of_the_cameras_is_not_enough_beside_a_table(self):
        self.assertEqual(self.sessions([4., None, None, None], ["queue", "queue", None, None]), [])

    def test_waiting_person_is_kept(self):
        self.assertEqual(len(self.sessions([4., None, None, None], ["queue", "queue", "queue", None])), 1)
        self.assertEqual(len(self.sessions([None] * 4, ["queue", None, None, None])), 1)


if __name__ == "__main__":
    unittest.main()
