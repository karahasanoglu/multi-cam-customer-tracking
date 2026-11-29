import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rig import rig_from_pair

SIZE = [1920, 1080]
SIZES = {c: SIZE for c in (13, 14, 15, 16)}


class RigTests(unittest.TestCase):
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


    def test_rig_from_cameras_is_exact_in_corrected_pixels(self):
        import json
        import tempfile
        from camera_model import save_cameras
        from pair_calibration import project
        from rig import rig_from_cameras
        sys.path.insert(0, str(ROOT / "tests"))
        from test_bundle_calib import scene
        cams = scene()
        with tempfile.TemporaryDirectory() as folder:
            path, tables = Path(folder) / "cams.json", Path(folder) / "tables.json"
            save_cameras(path, "E_s01", cams)
            tables.write_text(json.dumps({"13": {"1": 5}, "15": {"1": 1}}), encoding="utf-8")
            rig = rig_from_cameras(path, tables, "E_s01", [13, 14, 15, 16], SIZES)
        self.assertEqual(rig.tables[13], {1: 5})
        self.assertEqual(rig.lens[14], cams[14].k)
        floor, shoulder = np.float64([[3.6, 2.4, 0]]), np.float64([[3.6, 2.4, 1.1]])
        for (i, j), geometry in rig.pairs.items():
            u = {c: cams[c].project(floor, raw=False)[0] for c in (i, j)}
            np.testing.assert_allclose(project(geometry.ground, u[j]), u[i], atol=1e-6)
            s = {c: cams[c].project(shoulder, raw=False)[0] for c in (i, j)}
            np.testing.assert_allclose(project(geometry.seated_matrix, s[i]), s[j], atol=1e-6)
            line = geometry.fundamental @ [*s[i], 1]
            self.assertLess(abs(np.dot([*s[j], 1], line)) / np.linalg.norm(line[:2]), 1e-6)

    def test_rig_from_cameras_without_a_camera_model(self):
        import tempfile
        from camera_model import save_cameras
        from rig import rig_from_cameras
        sys.path.insert(0, str(ROOT / "tests"))
        from test_bundle_calib import scene
        cams = scene()
        with tempfile.TemporaryDirectory() as folder:
            path, tables = Path(folder) / "cams.json", Path(folder) / "tables.json"
            save_cameras(path, "E_s01", {c: cams[c] for c in (15, 16)})
            tables.write_text("{}", encoding="utf-8")
            rig = rig_from_cameras(path, tables, "E_s01", [14, 15, 16], SIZES)
        self.assertIsNone(rig.pairs[(14, 15)].ground)
        self.assertIsNotNone(rig.pairs[(15, 16)].ground)
        self.assertNotIn(14, rig.lens)


if __name__ == "__main__":
    unittest.main()
