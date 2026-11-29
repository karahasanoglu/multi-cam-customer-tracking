import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pair_calibration import calibrate, project
from rig import ground_transfer, load_rig, rig_from_pair

SIZE = [1920, 1080]
SIZES = {c: SIZE for c in (13, 14, 15, 16)}
POINTS = [[200, 300], [900, 250], [1500, 400], [300, 800], [1000, 900], [1600, 850], [700, 550], [1200, 600]]


def write_pair(folder, first, second, shift):
    """Translation calibration: second-camera pixel + shift = first-camera pixel."""
    pairs = [[[x + shift[0], y + shift[1]], [x, y]] for x, y in POINTS]
    data = calibrate("E_s01", [first, second], [SIZE, SIZE], pairs[:6], pairs[6:], [])
    path = folder / f"E_s01_cam{first}_cam{second}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path.name


def write_rig(folder, ground, epipolar=(), tables=None):
    path = folder / "rig.json"
    path.write_text(json.dumps(dict(sequence="E_s01", reference=15, ground=ground, epipolar=list(epipolar),
                                    tables=tables or {})), encoding="utf-8")
    return path


class RigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.c15_14 = write_pair(self.dir, 15, 14, (10, 0))
        self.c14_13 = write_pair(self.dir, 14, 13, (0, 5))
        self.c15_16 = write_pair(self.dir, 15, 16, (-20, 0))

    def tearDown(self):
        self.tmp.cleanup()

    def test_chain_composes_and_rejects_gap(self):
        path = write_rig(self.dir, {"14": [self.c15_14], "13": [self.c15_14, self.c14_13]})
        rig = load_rig(path, "E_s01", [13, 14, 15], SIZES)
        np.testing.assert_allclose(project(rig.to_reference[13], (100, 100)), (110, 105), atol=1e-3)
        np.testing.assert_allclose(rig.to_reference[15], np.eye(3))
        broken = write_rig(self.dir, {"14": [self.c15_14], "13": [self.c15_14, self.c15_16]})
        with self.assertRaisesRegex(ValueError, "zemin zinciri kopuk"):
            load_rig(broken, "E_s01", [13, 14, 15], SIZES)

    def test_ground_transfer_between_non_reference_cameras(self):
        path = write_rig(self.dir, {"14": [self.c15_14], "13": [self.c15_14, self.c14_13]})
        rig = load_rig(path, "E_s01", [13, 14, 15], SIZES)
        np.testing.assert_allclose(project(ground_transfer(rig, 13, 14), (100, 100)), (100, 105), atol=1e-3)
        np.testing.assert_allclose(rig.pairs[(13, 14)].ground, ground_transfer(rig, 14, 13))
        self.assertEqual(sorted(rig.pairs), [(13, 14), (13, 15), (14, 15)])
        self.assertIsNone(rig.pairs[(13, 14)].fundamental)

    def test_epipolar_order_must_match_pair(self):
        (self.dir / "wrong.json").write_text(json.dumps(dict(sequence="E_s01", cameras=[16, 15],
                                                             image_sizes=[SIZE, SIZE], fit=[], check=[])))
        path = write_rig(self.dir, {"16": [self.c15_16]}, ["wrong.json"])
        with self.assertRaisesRegex(ValueError, "epipolar kamera sırası küçükten büyüğe olmalı"):
            load_rig(path, "E_s01", [15, 16], SIZES)

    def test_rig_from_pair_matches_legacy(self):
        from pair_calibration import load_calibration
        calibration = ROOT / "configs" / "E_s01_cam15_cam16.json"
        rig = rig_from_pair(calibration, None, "E_s01", [15, 16], SIZES)
        legacy = load_calibration(calibration, "E_s01", [15, 16], [SIZE, SIZE])
        np.testing.assert_allclose(rig.pairs[(15, 16)].ground, legacy["matrix"])
        self.assertEqual(rig.tables[16], {1: 1, 3: 2, 2: 3, 4: 4, 5: 5})
        self.assertEqual(rig.tables[15], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5})
        self.assertIsNotNone(rig.pairs[(15, 16)].fundamental)
        self.assertIsNotNone(rig.pairs[(15, 16)].seated_matrix)


if __name__ == "__main__":
    unittest.main()
