import unittest

import numpy as np

from cafe.core.multicam.lens import distort_points, undistort_image, undistort_points

SIZE = (1920, 1080)
POINTS = np.float64([[960, 540], [0, 0], [1919, 1079], [100, 540], [960, 30], [1500, 900], [300, 200]])


class LensTests(unittest.TestCase):
    def test_zero_k_is_identity(self):
        np.testing.assert_allclose(undistort_points(POINTS, 0.0, SIZE), POINTS)
        np.testing.assert_allclose(distort_points(POINTS, 0.0, SIZE), POINTS)

    def test_round_trip(self):
        for k in (-.35, -.1, .2):
            np.testing.assert_allclose(distort_points(undistort_points(POINTS, k, SIZE), k, SIZE), POINTS, atol=1e-6)

    def test_center_and_corners_stay_and_inner_points_stay_inside(self):
        out = undistort_points(np.float64([[960, 540], [0, 0], [1920, 1080], [0, 1080]]), -.3, SIZE)
        np.testing.assert_allclose(out, [[960, 540], [0, 0], [1920, 1080], [0, 1080]], atol=1e-9)
        inner = undistort_points(POINTS, -.3, SIZE)
        self.assertTrue((inner >= -1e-6).all() and (inner[:, 0] < 1920).all() and (inner[:, 1] < 1080).all())

    def test_barrel_correction_moves_mid_edge_points_toward_center(self):
        mid = undistort_points(np.float64([[100, 540]]), -.3, SIZE)[0]
        self.assertGreater(mid[0], 100)
        self.assertAlmostEqual(mid[1], 540)

    def test_undistort_image_moves_pixel_like_points(self):
        image = np.zeros((1080, 1920), np.uint8)
        raw = np.array([1650.0, 250.0])
        image[248:253, 1648:1653] = 255
        out = undistort_image(image, -.3)
        ys, xs = np.nonzero(out > 128)
        np.testing.assert_allclose([xs.mean(), ys.mean()], undistort_points(raw[None], -.3, SIZE)[0], atol=1.5)

    def test_barrel_out_of_frame_point_does_not_wrap_or_explode(self):
        R = np.hypot(*SIZE) / 2
        k = -0.38
        p = np.array([[960.0 + (np.sqrt(-1.0 / k) + 0.05) * R, 540.0]])
        u = undistort_points(p, k, SIZE)[0]
        self.assertTrue(np.isfinite(u).all())
        self.assertGreater(u[0], 960.0)


if __name__ == "__main__":
    unittest.main()
