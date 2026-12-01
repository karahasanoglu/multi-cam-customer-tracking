import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_multicam import align_frames, compose_panes


class MultiCamTests(unittest.TestCase):
    def test_sync_gap_or_short_camera(self):
        with self.assertRaisesRegex(ValueError, "2"):
            list(align_frames([[(1, 0, 1), (2, .2, 2)], [(1, 0, 3)]]))
        with self.assertRaisesRegex(ValueError, "2"):
            list(align_frames([[(1, 0, 1), (3, .4, 2)]] * 2))

    def test_videos_stop_at_the_shortest(self):
        self.assertEqual(len(list(align_frames([[(1, 0, 1), (2, .2, 2)], [(1, 0, 3)]], strict=False))), 1)

    def test_compose_panes_layouts(self):
        pane = np.full((540, 960, 3), 7, np.uint8)
        self.assertEqual(compose_panes([pane] * 2).shape, (540, 1920, 3))
        self.assertEqual(compose_panes([pane] * 4).shape, (1080, 1920, 3))
        three = compose_panes([pane] * 3)
        self.assertEqual(three.shape, (1080, 1920, 3))
        self.assertFalse(three[540:, 960:].any())
        self.assertTrue(three[540:, :960].all())


if __name__ == "__main__":
    unittest.main()
