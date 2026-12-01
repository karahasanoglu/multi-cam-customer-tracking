import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from camera_model import save_cameras
from rig import rig_from_cameras
from test_bundle_calib import scene

SIZES = {c: [1920, 1080] for c in (13, 14, 15, 16)}


class RigTests(unittest.TestCase):
    def rig(self, models, cams, tables="{}"):
        with tempfile.TemporaryDirectory() as folder:
            path, table_path = Path(folder) / "cams.json", Path(folder) / "tables.json"
            save_cameras(path, "E_s01", models)
            table_path.write_text(tables, encoding="utf-8")
            return rig_from_cameras(path, table_path, "E_s01", cams, SIZES)

    def test_projections_are_exact_in_corrected_pixels(self):
        cams = scene()
        rig = self.rig(cams, [13, 14, 15, 16], json.dumps({"13": {"1": 5}}))
        self.assertEqual(rig.tables[13], {1: 5})
        self.assertEqual(rig.lens[14], cams[14].k)
        point = np.float64([3.6, 2.4, 1.1])
        for c, P in rig.projections.items():
            q = P @ np.append(point, 1.0)
            np.testing.assert_allclose(q[:2] / q[2], cams[c].project(point, raw=False)[0], atol=1e-6)

    def test_a_camera_without_a_model_is_refused(self):
        cams = scene()
        with self.assertRaises(ValueError):
            self.rig({c: cams[c] for c in (15, 16)}, [14, 15, 16])


if __name__ == "__main__":
    unittest.main()
