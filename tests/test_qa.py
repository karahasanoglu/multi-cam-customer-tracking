import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from cafe.core.multicam import camera_model
from cafe import config
from cafe.core.multicam import qa
from cafe.core.multicam import tracklet_ids as ti
from cafe.core.multicam import world_tracking as wt
from test_world_tracking import CAMS, P, look_at, person


def scene(frames, people):
    """people: {(kamera, yerel id): (yer, görünüş, ilk kare, son kare)}. Dönüş: (kanıt, satırlar, saniyeler)."""
    ev, rows = ti.Evidence([1, 2], P), []
    for f in range(1, frames + 1):
        groups = {1: [], 2: []}
        for (cam, local), (xy, look, first, last) in people.items():
            if first <= f <= last:
                groups[cam].append(person(cam, local, xy, look=look))
                rows.append((f, cam, local))
        ev.add(f, groups)
    rows = pd.DataFrame(rows, columns=["frame", "camera", "local_id"])
    return ev, rows, {f: (f - 1) / 5 for f in range(1, frames + 1)}


def gids(rows, table):
    """table: {(kamera, yerel id): kimlik ya da (kare sınırı, önceki kimlik, sonraki kimlik)}."""
    out = []
    for f, c, l in rows.itertuples(index=False):
        g = table[(c, l)]
        out.append(g if isinstance(g, int) else (g[1] if f < g[0] else g[2]))
    return np.array(out)


class QaTests(unittest.TestCase):
    def test_correct_ids_raise_no_alarm(self):
        ev, rows, times = scene(40, {(1, 1): ((-1, 0), 0, 1, 40), (2, 1): ((-1, 0), 0, 1, 40),
                                     (1, 2): ((1.5, 0), 1, 1, 40), (2, 2): ((1.5, 0), 1, 1, 40)})
        out = qa.compute(rows, gids(rows, {(1, 1): 1, (2, 1): 1, (1, 2): 2, (2, 2): 2}), ev, times)
        for k in ("duplicate_boxes", "speed_jumps", "ghost_links", "spatial_breaks", "interior_births",
                  "interior_deaths", "flicker_ids"):
            self.assertEqual(out[k], 0, k)
        self.assertEqual(out["xcam_contradiction"], 0.0)
        self.assertEqual(out["ids"], 2)

    def test_two_people_under_one_id_contradict_in_3d(self):
        ev, rows, times = scene(20, {(1, 1): ((-1, 0), 0, 1, 20), (2, 1): ((1.5, 0), 1, 1, 20)})
        out = qa.compute(rows, gids(rows, {(1, 1): 1, (2, 1): 1}), ev, times)
        self.assertGreater(out["xcam_contradiction"], .5)

    def test_an_id_that_changes_mid_clip_is_a_ghost_link(self):
        ev, rows, times = scene(40, {(1, 1): ((0, 0), 0, 1, 40), (2, 1): ((0, 0), 0, 1, 40)})
        out = qa.compute(rows, gids(rows, {(1, 1): (20, 1, 2), (2, 1): (20, 1, 2)}), ev, times)
        self.assertEqual(out["ghost_links"], 1)
        self.assertEqual(out["spatial_breaks"], 1)
        self.assertEqual(out["interior_births"], 1)
        self.assertEqual(out["interior_deaths"], 1)

    def test_one_id_on_two_boxes_of_a_camera_is_a_duplicate(self):
        ev, rows, times = scene(10, {(1, 1): ((-1, 0), 0, 1, 10), (1, 2): ((1.5, 0), 1, 1, 10)})
        out = qa.compute(rows, gids(rows, {(1, 1): 1, (1, 2): 1}), ev, times)
        self.assertEqual(out["duplicate_boxes"], 10)

    def test_a_triangulated_jump_is_counted(self):
        ev, rows, times = scene(20, {(1, 1): ((-1, 0), 0, 1, 10), (2, 1): ((-1, 0), 0, 1, 10),
                                     (1, 2): ((2, 0), 0, 11, 20), (2, 2): ((2, 0), 0, 11, 20)})
        out = qa.compute(rows, np.ones(len(rows), int), ev, times)
        self.assertEqual(out["speed_jumps"], 1)

    def test_empty_and_no_id_rows_return_zeroed_qa(self):
        ev = ti.Evidence([1, 2], P)
        rows = pd.DataFrame([(1, 1, 1)], columns=["frame", "camera", "local_id"])
        out = qa.compute(rows, np.array([ti.NO_ID]), ev)
        self.assertEqual(out["ids"], 0)
        self.assertEqual(out["duplicate_boxes"], 0)
        self.assertEqual(out["orphans"], 0)

    def test_visible_cams_applies_lens_distortion(self):
        cams = camera_model.load_cameras(config.seq_config("E_s01", "cameras"))
        P_e = {c: m.P for c, m in cams.items()}
        ev = ti.Evidence(list(cams), P_e, {c: m.size for c, m in cams.items()},
                         lens={c: m.k for c, m in cams.items()})
        pt = np.array([[-3.0, -4.0, qa.HEAD_Z]])
        raw_vis = sum(
            m.depth(pt)[0] > 0 and 0 <= m.project(pt, True)[0][0] < m.size[0]
            and 0 <= m.project(pt, True)[0][1] < m.size[1]
            for m in cams.values()
        )
        self.assertEqual(qa._visible_cams(ev, (-3.0, -4.0)), raw_vis)

    def test_orphans_counts_only_true_single_cam_including_seated(self):
        cam3 = look_at((0.0, 4.0, 2.5))
        P3 = {1: P[1], 2: P[2], 3: cam3.P}
        ev = ti.Evidence([1, 2, 3], P3)
        rows = []
        # G1: seen in 2 cams frames 1..5, then 1 cam frames 6..40 (7s single-cam tail, NOT a single-cam orphan).
        # G2: seated (feet hidden!) seen ONLY in cam 1 frames 1..35 (7s > ORPHAN=5s) -> IS an orphan.
        for f in range(1, 41):
            g1 = [person(1, 1, (-0.5, 0), look=0)]
            if f <= 35:
                g1.append(person(1, 2, (0.5, 0), posture="Sitting", look=1))
            g2 = [person(2, 1, (-0.5, 0), look=0)] if f <= 5 else []
            ev.add(f, {1: g1, 2: g2, 3: []})
            rows.append((f, 1, 1))
            if f <= 35:
                rows.append((f, 1, 2))
            if f <= 5:
                rows.append((f, 2, 1))
        df = pd.DataFrame(rows, columns=["frame", "camera", "local_id"])
        times = {f: (f - 1) / 5.0 for f in range(1, 41)}
        out = qa.compute(df, gids(df, {(1, 1): 1, (2, 1): 1, (1, 2): 2}), ev, times)
        self.assertEqual(out["orphans"], 1)

    def test_scene_cut_excludes_false_ghost_links_and_spatial_breaks(self):
        ev, rows, times = scene(40, {(1, 1): ((0, 0), 0, 1, 40), (2, 1): ((0, 0), 0, 1, 40)})
        out = qa.compute(rows, gids(rows, {(1, 1): (20, 1, 2), (2, 1): (20, 1, 2)}), ev, times, scene_cuts=[20])
        self.assertEqual(out["ghost_links"], 0)
        self.assertEqual(out["spatial_breaks"], 0)
        self.assertEqual(out["interior_births"], 0)
        self.assertEqual(out["interior_deaths"], 0)

    def test_bimodal_flicker_pair_error_and_border_exemption(self):
        # G1: 24 clean embeddings split 12/12 across orthogonal looks -> bimodal_ids == 1; plus pair_error populated.
        # G2: 3 frames (0.4s < FLICKER=2s) -> flicker_ids == 1.
        # G3: 3D contradicting views with cut=True -> border exemption keeps xcam_contradiction == 0.
        ev = ti.Evidence([1, 2], P)
        rows = []
        for f in range(1, 25):
            look = 0 if f <= 12 else 1
            g1 = [person(1, 1, (0, 0), look=look), person(1, 3, (-1, 0), look=2)]
            g2 = [person(2, 1, (0, 0), look=look), replace(person(2, 3, (1.5, 0), look=2), cut=True)]
            if f <= 3:
                g1.append(person(1, 2, (1.5, 0.5), look=4))
            ev.add(f, {1: g1, 2: g2})
            rows += [(f, 1, 1), (f, 2, 1), (f, 1, 3), (f, 2, 3)]
            if f <= 3:
                rows.append((f, 1, 2))
        df = pd.DataFrame(rows, columns=["frame", "camera", "local_id"])
        times = {f: (f - 1) / 5.0 for f in range(1, 25)}
        out = qa.compute(df, gids(df, {(1, 1): 1, (2, 1): 1, (1, 2): 2, (1, 3): 3, (2, 3): 3}), ev, times)
        self.assertEqual(out["bimodal_ids"], 1)
        self.assertEqual(out["flicker_ids"], 1)
        self.assertEqual(out["xcam_contradiction"], 0.0)
        self.assertIn("1-2", out["pair_error"])


class EvidenceRecordTests(unittest.TestCase):
    def test_every_observation_is_recorded_with_its_floor_position(self):
        ev, rows, _ = scene(3, {(1, 1): ((-1, .5), 0, 1, 3), (2, 1): ((-1, .5), 0, 1, 3)})
        obs, kpts, emb = ev.observations()
        self.assertEqual(len(obs), len(rows))
        cols = {c: i for i, c in enumerate(ti.OBS_COLS)}
        np.testing.assert_allclose(obs[:, [cols["fx"], cols["fy"]]], np.tile([-1, .5], (len(obs), 1)), atol=1e-6)
        self.assertEqual(kpts.shape, (len(obs), 17, 3))
        self.assertEqual(emb.shape[0], len(obs))

    def test_pair_rows_carry_the_triangulated_position(self):
        ev, _, _ = scene(1, {(1, 1): ((.5, -.5), 0, 1, 1), (2, 1): ((.5, -.5), 0, 1, 1)})
        row = ev.all_rows()[0]
        cols = {c: i for i, c in enumerate(ti.ROW_COLS)}
        self.assertEqual(row[cols["result"]], 1)
        np.testing.assert_allclose(row[[cols["x"], cols["y"]]], [.5, -.5], atol=1e-3)
        self.assertLess(row[cols["error"]], 1e-3)

    def test_the_detail_keeps_the_verdict_and_measures_a_contradiction(self):
        a, b = person(1, 1, (-1, 0)), person(2, 1, (1.5, 0))
        verdict, error, xy, _ = wt.agreement_detail(a, P[1], b, P[2])
        self.assertIs(verdict, False)
        self.assertIs(wt.agreement(a, P[1], b, P[2]), False)
        self.assertGreater(error, wt.SETTINGS["triangulation_error"])
        self.assertIsNotNone(xy)

    def test_old_evidence_without_records_still_loads(self):
        import pickle
        rows = np.array([[1, 1, 7, 2, 3, 1, 1, 0]], float)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.pkl"
            path.write_bytes(pickle.dumps(dict(cams=[1, 2], frames={(1, 7): [1], (2, 3): [1]}, clean={}, rows=rows)))
            ev = ti.Evidence.load(path)
        self.assertEqual(ev.all_rows().shape, (1, len(ti.ROW_COLS)))
        self.assertEqual(len(ev.observations()[0]), 0)


if __name__ == "__main__":
    unittest.main()
