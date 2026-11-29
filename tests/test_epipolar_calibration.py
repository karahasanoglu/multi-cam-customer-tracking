import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epipolar import (calibrate_fundamental, epipolar_distances, fit_tabletop,
                      load_fundamental, load_seated_matrix)


SIZES = [[1920, 1080], [1920, 1080]]
CAMS = [15, 16]


def make_pairs(planar=False):
    rng = np.random.default_rng(44)
    scene = rng.uniform([-2.5, -1.4, 5], [2.5, 1.4, 11], (24, 3))
    if planar:
        scene[:, 2] = 8
    angle = .13
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                         [-np.sin(angle), 0, np.cos(angle)]])
    second = scene @ rotation.T + [-1.3, .4, .3]
    images = [p[:, :2] / p[:, 2, None] * [1100, 1120] + [960, 540] for p in (scene, second)]
    return np.stack(images, axis=1)


class EpipolarCalibrationTests(unittest.TestCase):
    def test_load_validates_metadata_and_preserves_matrix_direction(self):
        pairs = make_pairs().tolist()
        data = dict(sequence="E_s01", cameras=CAMS, image_sizes=SIZES, fit=pairs[:20], check=pairs[20:])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epipolar.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            matrix = load_fundamental(path, "E_s01", tuple(CAMS), tuple(map(tuple, SIZES)))
            for seq, cams, sizes in [("other", CAMS, SIZES), ("E_s01", [16, 15], SIZES),
                                     ("E_s01", CAMS, [[1280, 720], SIZES[1]])]:
                with self.subTest(seq=seq, cams=cams, sizes=sizes), self.assertRaises(ValueError):
                    load_fundamental(path, seq, cams, sizes)
        self.assertEqual(np.linalg.matrix_rank(matrix), 2)
        self.assertLess(epipolar_distances(matrix, pairs).max(), .01)
        self.assertGreater(epipolar_distances(matrix.T, pairs).max(), 10)

    def test_robust_fit_survives_annotation_noise_and_mismatches(self):
        pairs = make_pairs()
        fit = pairs[:20].copy()
        fit += np.random.default_rng(55).normal(0, .7, fit.shape)
        fit[[2, 6, 10], 1] += [70, 90]
        matrix, errors = calibrate_fundamental("E_s01", CAMS, SIZES, fit, pairs[20:])
        self.assertLess(errors.max(), 4)
        self.assertGreater(epipolar_distances(matrix, fit[[2, 6, 10]]).min(), 20)

    def test_rank_two_fit_with_eight_pairs(self):
        pairs = make_pairs()
        pairs += np.random.default_rng(2).normal(0, .7, pairs.shape)
        matrix, errors = calibrate_fundamental("E_s01", CAMS, SIZES, pairs[:8], pairs[20:])
        self.assertEqual(np.linalg.matrix_rank(matrix), 2)
        self.assertLess(errors.max(), 12)

    def test_rejects_planar_fit_even_with_click_noise(self):
        pairs = make_pairs(planar=True)
        pairs += np.random.default_rng(55).normal(0, .5, pairs.shape)
        with self.assertRaisesRegex(ValueError, "degenerate|noncoplanar"):
            calibrate_fundamental("E_s01", CAMS, SIZES, pairs[:20], pairs[20:])

    def test_rejects_wrong_or_reused_held_out_pair(self):
        pairs = make_pairs()
        check = pairs[20:].copy()
        check[0, 1, 1] += 45
        with self.assertRaisesRegex(ValueError, "check errors"):
            calibrate_fundamental("E_s01", CAMS, SIZES, pairs[:20], check)
        check[0] = pairs[0]
        with self.assertRaisesRegex(ValueError, "distinct"):
            calibrate_fundamental("E_s01", CAMS, SIZES, pairs[:20], check)


class TabletopCalibrationTests(unittest.TestCase):
    def test_shoulder_transfer_matches_scaled_plane_parallax(self):
        ground = np.array([[1.03, .07, -25], [.02, .95, 18], [.0002, -.00005, 1]])
        parallax = np.outer([200, 50, .2], [.0001, -.0006, .7])
        tabletop = ground + parallax
        first = np.array([[300, 450], [800, 400], [330, 750], [1000, 850], [465, 640], [920, 650]])
        projected = np.column_stack((first, np.ones(len(first)))) @ tabletop.T
        second = projected[:, :2] / projected[:, 2, None]
        pairs = np.stack((first, second), axis=1).tolist()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epipolar.json"
            path.write_text(json.dumps(dict(tabletop=pairs)), encoding="utf-8")
            shoulder = load_seated_matrix(path, -10 * np.linalg.inv(ground), SIZES)
        expected = ground + 1.8 * parallax
        np.testing.assert_allclose(shoulder / shoulder[2, 2], expected / expected[2, 2], rtol=1e-4, atol=1e-4)

    def test_absent_tabletop_preserves_optional_transfer(self):
        self.assertIsNone(load_seated_matrix(None, None, SIZES))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epipolar.json"
            for data in ({}, {"tabletop": []}):
                path.write_text(json.dumps(data), encoding="utf-8")
                self.assertIsNone(load_seated_matrix(path, None, SIZES))

    def test_rejects_degenerate_and_inconsistent_tabletop_pairs(self):
        points = make_pairs(planar=True)[:7]
        with self.assertRaisesRegex(ValueError, "four"):
            fit_tabletop(points[:3], SIZES)
        collinear = points.copy()
        collinear[:, 0, 1] = 300
        with self.assertRaisesRegex(ValueError, "collinear"):
            fit_tabletop(collinear, SIZES)
        points[0, 1] += [50, 70]
        with self.assertRaisesRegex(ValueError, "errors"):
            fit_tabletop(points, SIZES)

    def test_pilot_calibration_files_load(self):
        """run_multicam loads the epipolar sidecar next to the ground file; both must stay valid."""
        from pair_calibration import load_calibration
        configs = Path(__file__).resolve().parents[1] / "configs"
        ground = load_calibration(configs / "E_s01_cam15_cam16.json", "E_s01", CAMS, SIZES)
        sidecar = configs / "E_s01_cam15_cam16_epipolar.json"
        load_fundamental(sidecar, "E_s01", CAMS, SIZES)
        self.assertIsNotNone(load_seated_matrix(sidecar, ground["matrix"], SIZES))



if __name__ == "__main__":
    unittest.main()
