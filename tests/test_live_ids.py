import unittest

import numpy as np

from cafe.core.multicam.windowed_ids import IdView, RAW_MIN_ROWS


class IdViewSourceTests(unittest.TestCase):
    def test_logs_the_source_without_changing_display_ids(self):
        view = IdView()
        self.assertEqual(view.lookup(0, 1, 1, 7), (1, "provisional"))
        self.assertEqual(view.lookup(1, 1, 1, 7), (1, "provisional"))
        self.assertEqual(view.lookup(1, 1, 1, 0), (0, "unassigned"))
        view.mark(0, 1)

        view.update(0, [(1, 1)] * RAW_MIN_ROWS, [7] * RAW_MIN_ROWS,
                    np.full(RAW_MIN_ROWS, 12), [], 50)
        self.assertEqual(view.lookup(0, 1, 1, 7), (1, "corrected"))
        self.assertEqual(view.lookup(100, 1, 1, 8), (1, "local_fallback"))
        self.assertEqual(view.lookup(100, 1, 2, 7), (1, "raw_fallback"))
        self.assertEqual(view(100, 1, 2, 7), 1)
