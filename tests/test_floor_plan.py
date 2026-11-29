import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from floor_plan import load_plan
from lens import distort_points

SIZE = [1920, 1080]
# Ground truth: plan metres = (u - 200) / 200, (v - 100) / 200 in corrected pixels.
CORRECTED = [[300, 200], [1500, 220], [1700, 900], [250, 950], [900, 500], [1200, 700], [600, 800], [1000, 300]]


def plan_of(uv):
    return [(uv[0] - 200) / 200, (uv[1] - 100) / 200]


def write(folder, k, check_shift=0.0):
    pairs = [[uv, plan_of(uv)] for uv in CORRECTED]
    check = [[p[0], [p[1][0] + check_shift, p[1][1]]] for p in pairs[6:]]
    data = {"sequence": "E_s01", "approximate": True,
            "cameras": {"13": {"k": k, "image_size": SIZE, "fit": pairs[:6], "check": check}}}
    path = Path(folder) / "plan.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class FloorPlanTests(unittest.TestCase):
    def test_to_plan_returns_metres(self):
        with tempfile.TemporaryDirectory() as d:
            cam = load_plan(write(d, 0.0), {13: SIZE})[13]
            np.testing.assert_allclose(cam.to_plan(np.float64([[600, 500]])), [[2.0, 2.0]], atol=1e-6)

    def test_large_check_error_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "0.75"):
                load_plan(write(d, 0.0, check_shift=1.0), {13: SIZE})

    def test_lens_correction_comes_before_homography(self):
        with tempfile.TemporaryDirectory() as d:
            cam = load_plan(write(d, -.26), {13: SIZE})[13]
            raw = distort_points(np.float64([[600, 500]]), -.26, SIZE)
            np.testing.assert_allclose(cam.to_plan(raw), [[2.0, 2.0]], atol=1e-6)


class ReferenceCameraTests(unittest.TestCase):
    def test_reference_camera_with_four_exact_points_needs_no_check(self):
        pairs = [[uv, plan_of(uv)] for uv in CORRECTED[:4]]
        data = {"cameras": {"15": {"k": 0.0, "image_size": SIZE, "reference": True, "fit": pairs}}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plan.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            cam = load_plan(path, {15: SIZE})[15]
            np.testing.assert_allclose(cam.to_plan(np.float64([[600, 500]])), [[2.0, 2.0]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
