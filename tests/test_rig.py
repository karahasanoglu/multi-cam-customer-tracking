import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cafe.core.multicam.camera_model import load_sequence_rig, save_cameras, table_conflicts, table_plan_centres
from test_bundle_calib import scene
from test_world_tracking import CAMS

SIZES = {c: [1920, 1080] for c in (13, 14, 15, 16)}


class RigTests(unittest.TestCase):
    def rig(self, models, cams, tables="{}"):
        with tempfile.TemporaryDirectory() as folder:
            path, table_path = Path(folder) / "cams.json", Path(folder) / "tables.json"
            save_cameras(path, "E_s01", models)
            table_path.write_text(tables, encoding="utf-8")
            return load_sequence_rig(path, table_path, "E_s01", cams, SIZES)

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

    def test_the_same_table_seen_by_two_cameras_lands_on_one_spot(self):
        def polygon(cam, x, y):
            corners = [(x - .4, y - .4, .75), (x + .4, y - .4, .75), (x + .4, y + .4, .75), (x - .4, y + .4, .75)]
            return CAMS[cam].project(corners)
        centres = {c: table_plan_centres({1: polygon(c, 0, 0), 2: polygon(c, 2, 0)}, CAMS[c]) for c in CAMS}
        np.testing.assert_allclose(centres[1][1], centres[2][1], atol=.05)
        self.assertEqual(table_conflicts(centres, {1: {1: 1, 2: 2}, 2: {1: 1, 2: 2}}), [])
        swapped = table_conflicts(centres, {1: {1: 1, 2: 2}, 2: {1: 2, 2: 1}})
        self.assertEqual({s for s, *_ in swapped}, {1, 2})


if __name__ == "__main__":
    unittest.main()
