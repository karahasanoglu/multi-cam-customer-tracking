import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from cafe import config
from cafe.core.tracking import common, zones
from cafe.core.tracking.posture import TrackPosture, pose_features
from cafe.core.tracking.reid import ReID, Relinker
from cafe.core.tracking.runtime_io import open_source, publish, staging_directory


BOX = np.array([0., 0., 60., 100.])
KP = np.zeros((17, 3), np.float32)
POLY = zones.box_poly(BOX)
SITTING = ("Sitting", .95, False, "Sitting")


class RuntimeTests(unittest.TestCase):
    def test_role_merge_and_table_return(self):
        scene = common.Scene({"staff": [POLY], "table": {2: POLY, 7: POLY + 500}}, 5)
        rows = csv.writer(io.StringIO())

        def see(frame, tid, box, merges=None):
            people, _ = scene.update(frame, [box], [tid], [.9], [KP], [SITTING],
                                     merges or {}, set(), rows, None, (frame, frame / 5))
            return people

        for f in range(1, 9):
            see(f, 1, BOX)
        see(9, 2, BOX)
        self.assertEqual(see(10, 1, BOX, {2: 1})[0][2], "Personel")
        self.assertEqual(see(11, 1, BOX + 500)[0][2], "Personel")
        for f in (1, 2, 3):
            people = see(f, 3, BOX + 500)
        self.assertEqual(people[0][-1], 7)
        self.assertEqual(see(5, 3, BOX + 500)[0][-1], 7)
        self.assertEqual(see(45, 3, BOX)[0][-1], 2)
        scene.remap({}, {1, 3})
        self.assertFalse(scene.seen or scene.staff or scene.tables or scene.last)

    def test_a_customer_who_waited_at_the_counter_stops_being_staff_at_a_table(self):
        scene = common.Scene({"staff": [POLY], "table": {7: POLY + 500}}, 5)
        rows = csv.writer(io.StringIO())

        def see(frame, box):
            people, _ = scene.update(frame, [box], [1], [.9], [KP], [SITTING], {}, set(), rows, None,
                                     (frame, frame / 5))
            return people[0] if people else None

        for f in range(1, 11):
            person = see(f, BOX)
        self.assertEqual(person[2], "Personel")
        for f in range(11, 40):
            person = see(f, BOX + 500)
        self.assertEqual(person[2], "At table")
        self.assertEqual(person[-1], 7)

    def test_relink_collision_and_expiry(self):
        emb = np.array([1., 0.])
        other = emb[::-1]
        def simulate(reverse):
            link = Relinker(5, .7, 2, 4, 3, 5, 40)
            self.assertEqual(link(1, [(1, BOX, emb)]), [1])
            self.assertEqual(link(2, [(2, BOX, other)]), [2])
            self.assertEqual(link(3, [(2, BOX, emb)]), [1])
            self.assertEqual(link.merges, {2: 1})
            group = [(1, BOX, other), (2, BOX, emb)]
            if reverse:
                group.reverse()
            ids = dict(zip([g[0] for g in group], link(4, group)))
            self.assertEqual(ids[2], 1)
            link(50, [])
            self.assertFalse(link.gal or link.mapping or link.recent or link.last)
            return ids
        self.assertEqual(simulate(False), simulate(True))

    def test_features_batch_and_gap(self):
        keypoints = KP.copy()
        keypoints[0] = (12, 30, .8)
        smaller = keypoints.copy()
        smaller[:, :2] *= 2 / 3
        np.testing.assert_allclose(pose_features(BOX[None], keypoints[None], 1080),
                                   pose_features((BOX * 2 / 3)[None], smaller[None], 720), atol=1e-6)
        model = TrackPosture("cpu")
        boxes = [BOX, BOX + 25]
        labels, confidence = model.classify_tracks(1, [3, 9], boxes, [KP, KP], 1080)
        for i, box in enumerate(boxes):
            expected, scores = model.predict([pose_features(box[None], KP[None], 1080)])
            self.assertEqual(labels[i], expected[0])
            self.assertAlmostEqual(confidence[i], scores[0], places=5)
        model.smooth(1, [3], [0], [.95], [False])
        model.smooth(2, [3], [1], [.95], [False])
        self.assertEqual(model.smooth(4, [3], [1], [.95], [False])[0][-1], "Sitting")
        with patch.object(model, "predict", wraps=model.predict) as call:
            model.classify_tracks(4, [3], [BOX + 300], [KP], 1080)
            np.testing.assert_equal(call.call_args.args[0][0][-1, -4:-1], np.zeros(3))
        model.classify_tracks(44, [3], [BOX], [KP], 1080)
        self.assertEqual(len(model.history[3]), 1)
        model.remap({9: 3}, set())
        self.assertEqual([obs[0] for obs in model.history[3]], [44])
        model.remap({}, {3})
        self.assertFalse(model.history or model.smoothers or model.last)

    def test_mirror_removes_detection_and_keypoints(self):
        result = Mock()
        import torch
        result.boxes.data = torch.tensor([[*BOX, .9, 0]])
        result.keypoints.data = torch.tensor(KP[None])
        model = Mock()
        model.predict.return_value = [result]
        boxes, points = common.detect(model, None, 640, "cpu", {"mirror": [POLY]})
        self.assertEqual((boxes.shape, points.shape), ((0, 6), (0, 17, 3)))

    def test_zones_legacy_ids_and_size(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "zones.json"
            tables = [{"type": "table", "points": POLY.tolist()} for _ in range(2)]
            data = zones.validate({"zones": tables})
            self.assertEqual([z["id"] for z in tables], [1, 2])
            tables.pop(0)
            data["image_size"] = [1920, 1080]
            path.write_text(json.dumps(data))
            self.assertEqual(list(zones.load(path, (1920, 1080))["table"]), [2])
            with self.assertRaises(ValueError):
                zones.load(path, (1280, 720))
            tables.append(tables[0].copy())
            with self.assertRaises(ValueError):
                zones.validate(data)

    def test_source_clock_and_resource_release(self):
        for rate, expected in [(2, [1, 2, 3, 4, 5, 6, 7]), (12, [1, 4, 6])]:
            cap = Mock()
            cap.read.side_effect = [(True, 1)] * 7 + [(False, None)]
            cap.get.side_effect = lambda prop: {cv2.CAP_PROP_FPS: rate, cv2.CAP_PROP_FRAME_COUNT: 7}.get(prop, 0)
            with patch("cafe.core.tracking.runtime_io.cv2.VideoCapture", return_value=cap):
                with open_source(SimpleNamespace(video="input")) as (_, count, _, frames):
                    observations = list(frames)
            self.assertEqual(count, len(expected))
            self.assertEqual([f for f, _, _ in observations], expected)
            np.testing.assert_allclose([t for _, t, _ in observations], [(f - 1) / rate for f in expected])
            cap.release.assert_called_once()

    def test_corrupt_jpeg_and_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            frames = root / "seq/cam01/frames"
            frames.mkdir(parents=True)
            (frames / "000001.jpg").write_bytes(b"broken")
            with patch.object(config, "DATA_DIR", root), patch.object(config, "CLIPS_DIR", root / "none"):
                with open_source(SimpleNamespace(video=None, seq="seq", cam=1)) as (_, _, _, images):
                    with self.assertRaisesRegex(ValueError, "000001"):
                        next(images)
            target = root / "result"
            target.mkdir()
            (target / "old").touch()
            partial = publish(staging_directory(target), target, "partial")
            self.assertTrue(partial.exists() and (target / "old").exists())
            publish(staging_directory(target), target, "complete")
            self.assertTrue(next(root.glob("result_previous_*/old")).exists())


    def test_quit_and_failed_writer_keep_previous_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(video="input", zones=None, imgsz=config.IMGSZ, show=True, debug_decisions=False)
            image = np.zeros((32, 32, 3), np.uint8)
            video = root / "input.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (32, 32))
            for _ in range(3):
                writer.write(image)
            writer.release()
            args.video = str(video)
            target = root / "pipeline/input"
            target.mkdir(parents=True)
            (target / "previous").touch()
            def make_step(*args):
                return lambda idx, frame: ([], [], [], [], [], {}, set())
            with patch.object(config, "OUT_DIR", root), patch.object(common, "parse_args", return_value=args):
                with patch.object(cv2, "imshow"), patch.object(cv2, "waitKey", return_value=ord("q")):
                    common.run("pipeline", make_step)
                partial = next(target.parent.glob("input_partial_*"))
                metadata = json.loads((partial / "run.json").read_text(encoding="utf-8"))
                self.assertEqual((metadata["frames"], metadata["status"]), (1, "partial"))
                failed = Mock()
                failed.isOpened.return_value = False
                with patch.object(cv2, "VideoWriter", return_value=failed):
                    with self.assertRaisesRegex(ValueError, "yazıcısı"):
                        common.run("pipeline", make_step)
                failed.release.assert_called_once()
                self.assertTrue((target / "previous").exists())

    def test_reid_clamps_border_and_out_of_bounds_boxes(self):
        import torch
        r = ReID.__new__(ReID)
        r.device = "cpu"
        r.half = False
        r.mean = torch.zeros(1, 3, 1, 1)
        r.std = torch.ones(1, 3, 1, 1)
        r.model = lambda x: torch.ones((x.shape[0], 512), dtype=torch.float32)
        out = r(np.zeros((480, 640, 3), np.uint8),
                np.array([[640., 10., 645., 100.], [10., 480., 50., 490.]], np.float32))
        self.assertEqual(out.shape, (2, 512))
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-5)

    def test_relinker_never_merges_tracks_that_coexisted(self):
        emb = np.array([1.0, 0.0])
        rk = Relinker(5, .7, 2., 4., 3, 5, 40, enabled=True)
        ids1 = rk(1, [(1, BOX, emb), (2, BOX + [5, 0, 5, 0], emb)])
        ids2 = rk(2, [(2, BOX + [5, 0, 5, 0], emb)])
        self.assertEqual(ids1, [1, 2])
        self.assertEqual(ids2, [2])
        self.assertEqual(rk.merges, {})

    def test_scene_remap_resolves_chained_merges(self):
        sc = common.Scene({}, 5)
        sc.seen.update({1: 10, 2: 5, 3: 2})
        sc.in_staff.update({1: 8, 2: 3, 3: 1})
        sc.staff.add(1)
        sc.remap({2: 3, 1: 2}, set())
        self.assertEqual(sc.seen[3], 17)
        self.assertEqual(sc.in_staff[3], 12)
        self.assertIn(3, sc.staff)
        self.assertNotIn(1, sc.seen)
        self.assertNotIn(2, sc.seen)

    def test_counter_standing_and_table_state_leave_rules(self):
        areas = {"counter": [POLY], "table": {1: POLY}}
        hidden_legs = KP.copy()
        visible_legs = KP.copy()
        visible_legs[13:17, 2] = 0.9
        self.assertEqual(common.counter_standing(areas, [BOX, BOX], [hidden_legs, visible_legs]), [True, False])
        ts = zones.TableState(leave_frames=2)
        self.assertEqual(ts(areas, BOX, KP, "Sitting"), 1)
        # Standing in place stays at table until foot moves >= TABLE_LEAVE_MOVE * h
        self.assertEqual(ts(areas, BOX, KP, "Standing"), 1)
        self.assertIsNone(ts(areas, BOX + [100, 0, 100, 0], KP, "Standing"))
        # Away from any table for leave_frames releases table even if still Sitting
        self.assertEqual(ts(areas, BOX, KP, "Sitting"), 1)
        self.assertEqual(ts(areas, BOX + 500, KP, "Sitting"), 1)
        self.assertIsNone(ts(areas, BOX + 500, KP, "Sitting"))
