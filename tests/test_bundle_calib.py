import unittest

import numpy as np

from cafe.core.multicam.camera_model import Camera, rotation_from_directions

from cafe.tools.bundle_calib import tool as bundle_calib

SIZE = (1920, 1080)
F, K_LENS = 580.0, -0.38


def look_at(C, target):
    """World->camera rotation: camera z towards target, x to the right, y down (world Z up)."""
    z = np.subtract(target, C) / np.linalg.norm(np.subtract(target, C))
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def scene():
    """Room 8 x 6 m; cameras 15/16 on one side, 13/14 opposite, all about 2.4 m high looking down."""
    centres = {15: [1.0, -0.5, 2.4], 16: [6.5, -0.3, 2.3], 13: [7.2, 6.6, 2.5], 14: [0.8, 6.4, 2.4]}
    targets = {15: [4.5, 3.5, 0], 16: [3.0, 3.2, 0], 13: [3.2, 2.0, 0], 14: [4.6, 2.4, 0]}
    return {c: Camera(F, K_LENS, look_at(centres[c], targets[c]), np.float64(centres[c]), SIZE) for c in centres}


class CameraModelTests(unittest.TestCase):
    def test_floor_homography_matches_projection(self):
        cam = scene()[13]
        X = np.float64([[2.0, 1.5, 0], [4.0, 3.0, 0], [5.5, 2.0, 0]])
        uv = cam.project(X, raw=False)
        h = np.column_stack([X[:, :2], np.ones(3)]) @ cam.plane_homography().T
        np.testing.assert_allclose(h[:, :2] / h[:, 2:], uv, atol=1e-6)
        table = X + [0, 0, .74]
        h = np.column_stack([X[:, :2], np.ones(3)]) @ cam.plane_homography(.74).T
        np.testing.assert_allclose(h[:, :2] / h[:, 2:], cam.project(table, raw=False), atol=1e-6)

    def test_to_plan_inverts_raw_projection(self):
        for cam in scene().values():
            X = np.float64([[3.0, 2.0, 0], [4.5, 3.5, 0], [2.5, 4.0, 0]])
            np.testing.assert_allclose(cam.to_plan(cam.project(X)), X[:, :2], atol=1e-6)

    def test_rotation_from_vanishing_directions(self):
        cam = scene()[14]
        vps = [cam.K @ cam.R[:, i] for i in range(3)]
        dirs = [np.linalg.inv(cam.K) @ v for v in vps]
        signs = [np.sign(d @ cam.R[:, i]) for i, d in enumerate(dirs)]
        R = rotation_from_directions([s * d for s, d in zip(signs, dirs)])
        np.testing.assert_allclose(R, cam.R, atol=1e-9)



def synthetic_landmarks(cams, noise=1.0, seed=0):
    """Orta masa (T grup 1), ayaklar ve zemin noktaları (F), vantilatör (V), yüksek noktalar (S), duvar dibi (L) ve
    dikey kenarlar (D); her kameraya görünürlükle ve gürültüyle izdüşürülür."""
    rng = np.random.default_rng(seed)
    pts = []
    table = [[3.3, 2.6], [4.7, 2.6], [4.7, 3.4], [3.3, 3.4]]
    pts += [("F", None, [x, y, 0]) for x, y in [[3.4, 2.7], [4.6, 2.7], [4.6, 3.3], [3.4, 3.3]]]
    pts += [("T", 1, [x, y, .74]) for x, y in table + [[3.9, 2.9], [4.2, 3.1]]]
    pts += [("F", None, [x, y, 0]) for x, y in [[1.0, 1.0], [6.8, 1.2], [1.5, 5.2], [6.5, 5.0], [2.2, 3.8],
                                                 [5.6, 2.0], [0.6, 3.0], [7.4, 3.3]]]
    pts += [("V", 2, [1.4, 4.6, 0]), ("V", 2, [1.4, 4.6, 1.3])]
    pts += [("S", None, [x, y, z]) for x, y, z in [[7.5, 0.6, 1.5], [7.5, 1.3, 1.5], [0.4, 5.6, 1.1], [3.0, 5.9, 1.8]]]
    lines = [("L", [[1.0, 5.9, 0], [7.0, 5.9, 0]]), ("L", [[0.1, 1.0, 0], [0.1, 5.0, 0]]),
             ("L", [[1.0, 0.1, 0], [6.0, 0.1, 0]]),
             ("D", [[0.1, 5.9, 0.2], [0.1, 5.9, 2.0]]), ("D", [[7.9, 0.1, 0.2], [7.9, 0.1, 2.0]]),
             ("D", [[7.9, 5.9, 0.2], [7.9, 5.9, 2.0]])]
    w, h = SIZE

    def seen(cam, X):
        q = cam.project(X)
        return (cam.depth(X) > 0).all() and ((q > 15) & (q < [w - 15, h - 15])).all(), q

    data = {"sequence": "E_s01", "image_size": list(SIZE), "points": [], "lines": []}
    for i, (kind, group, X) in enumerate(pts):
        obs = {}
        for c, cam in cams.items():
            ok, q = seen(cam, np.float64([X]))
            if ok:
                obs[str(c)] = (q[0] + rng.normal(0, noise, 2)).tolist()
        entry = {"name": f"P{i + 1:02d}", "type": kind, "obs": obs}
        if group:
            entry["group"] = group
        data["points"].append(entry)
    for i, (kind, ends) in enumerate(lines):
        obs = {}
        for c, cam in cams.items():
            a, b = np.float64(ends)
            sub = np.float64([a + .3 * (b - a), a + .7 * (b - a)]) if c % 2 else np.float64([a + .1 * (b - a), a + .5 * (b - a)])
            ok, q = seen(cam, sub)
            if ok:
                obs[str(c)] = (q + rng.normal(0, noise, (2, 2))).tolist()
        data["lines"].append({"name": f"L{i + 1:02d}", "type": kind, "obs": obs})
    return data


class BundleTests(unittest.TestCase):
    def test_recovers_lens_focal_and_floor(self):
        truth = {c: Camera(590.0, -0.36, cam.R, cam.C, SIZE) for c, cam in scene().items()}
        data = synthetic_landmarks(truth)
        rng = np.random.default_rng(1)
        lens_vp = {"cameras": {}, "sweep": [{"k": k, "f": {"13": 560.0}} for k in (-0.5, -0.38, -0.26, -0.18)]}
        for c, cam in truth.items():
            noise = cv2_rotation(rng.normal(0, np.radians(1.0), 3))
            quarter = 0 if c == 15 else int(rng.integers(4))
            lens_vp["cameras"][str(c)] = {"R": (noise @ cam.R @ bundle_calib.rot_z(quarter)).tolist()}
        problem, x, _ = bundle_calib.solve(data, lens_vp, verbose=False)
        self.assertLess(abs(x[0] / 590 - 1), .02)
        self.assertLess(abs(x[1] + .36), .02)
        solved = problem.cameras(x)
        grid = np.float64([[x_, y_, 0] for x_ in np.arange(1, 7.1, 1) for y_ in np.arange(1, 5.1, 1)])
        for c in truth:
            q = truth[c].project(grid)
            inside = ((q > 0) & (q < SIZE)).all(1) & (truth[c].depth(grid) > 0)
            est = solved[c].to_plan(q[inside])
            ref = grid[inside, :2]
            # Dünya çerçevesi yalnız düzlemde dönme ve ötelemeyle belirli: Procrustes hizalaması.
            a, b = est - est.mean(0), ref - ref.mean(0)
            u, _, vt = np.linalg.svd(a.T @ b)
            aligned = a @ (u @ vt)
            self.assertLess(np.abs(aligned - b).max(), .05, f"cam{c}")

    def test_solve_camera_subset_ignores_other_cameras_lines(self):
        truth = {c: Camera(590.0, -0.36, cam.R, cam.C, SIZE) for c, cam in scene().items()}
        data = synthetic_landmarks(truth, noise=0.0, seed=0)
        lens_vp = {
            "cameras": {str(c): {"R": cam.R.tolist()} for c, cam in truth.items()},
            "sweep": [{"k": k, "f": {"15": 580.0}} for k in (-0.5, -0.38, -0.2)],
        }
        problem, x, _ = bundle_calib.solve(data, lens_vp, cams=(15, 16), reference=15, k_starts=(-0.38,), verbose=False)
        self.assertEqual(problem.cams, [15, 16])
        self.assertEqual(set(problem.cameras(x)), {15, 16})


class ValidationTests(unittest.TestCase):
    def test_helpers_are_exact_on_true_cameras(self):
        from cafe.tools.validate_calib import tool as validate_calib
        cams = scene()
        head, foot = np.float64([[4.0, 3.0, 1.7]]), np.float64([[4.0, 3.0, 0]])
        for cam in cams.values():
            h = validate_calib.person_height(cam, cam.project(foot)[0], cam.project(head)[0])
            self.assertAlmostEqual(h, 1.7, places=6)
        point = {"obs": {str(c): cam.project(np.float64([[3.5, 2.8, .74]]))[0].tolist() for c, cam in cams.items()}}
        errors = [e for e, _ in validate_calib.transfer_errors(cams, point, .74, SIZE)]
        self.assertLess(max(errors), 1e-6)

    def test_v1_and_v8_respect_non_default_cams_and_missing_cam_subsample(self):
        from cafe.tools.validate_calib import tool as validate_calib
        cams = {c - 8: m for c, m in scene().items()}
        data = synthetic_landmarks(cams, noise=0.0, seed=0)
        lvp = {"cameras": {str(c): {"R": m.R.tolist()} for c, m in cams.items()},
               "sweep": [{"k": k, "f": {"5": 580.0}} for k in (-0.5, -0.38, -0.2)]}
        # Restrict points to a quick subset of 2 LOO points to keep test fast while exercising solve(cams=...).
        sub_data = dict(data, points=data["points"][:8] + [p for p in data["points"][8:] if p["type"] != "F"])
        r1 = validate_calib.v1(sub_data, lvp, cams, -0.38)
        self.assertGreater(r1["inner"]["n"], 0)
        self.assertEqual(r1["failed_runs"], 0)

        cams_e = scene()
        data_drop = synthetic_landmarks(cams_e, noise=0.0, seed=0)
        for line in data_drop["lines"]:
            line["obs"].pop("13", None)
        for pt in data_drop["points"][:-1]:
            pt["obs"].pop("13", None)
        lvp_e = {"cameras": {str(c): {"R": m.R.tolist()} for c, m in cams_e.items()},
                 "sweep": [{"k": k, "f": {"15": 580.0}} for k in (-0.5, -0.38, -0.2)]}
        rng = type("R", (), {"random": lambda self, n: np.r_[np.zeros(n - 1), 0.99]})()
        r8 = validate_calib.v8(data_drop, lvp_e, cams_e, -0.38, 1, rng)
        self.assertEqual(r8["failed_runs"], 1)
        self.assertFalse(r8["pass"])


def cv2_rotation(rvec):
    import cv2
    return cv2.Rodrigues(np.asarray(rvec, float))[0]


if __name__ == "__main__":
    unittest.main()
