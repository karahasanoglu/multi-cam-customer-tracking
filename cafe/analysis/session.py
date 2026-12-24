"""Canlı analiz oturumu: bir kesitin dört kamerasını kare kare işler, sonucu sabit gecikmeyle kaynak hızında yayınlar."""
import threading
import time
import traceback
from contextlib import ExitStack
from itertools import chain
from uuid import uuid4

import cv2
import torch
from ultralytics import YOLO

from cafe import config
from cafe.analysis import finalize, recording
from cafe.analysis.broadcast import Broadcaster
from cafe.analysis.composer import LOG_HEADER, PANE, FrameComposer
from cafe.analysis.decisions import DecisionMaker
from cafe.analysis.id_link import METHODS, IdLink
from cafe.analysis.run_state import FrameLog, RunState
from cafe.analysis.tracking import FrameTracker
from cafe.core.activity.grouping.common import load_groupnet
from cafe.core.multicam import staff
from cafe.core.multicam.camera_model import load_sequence_rig
from cafe.core.results import build, plan
from cafe.core.tracking import zones
from cafe.core.tracking.common import detect_many
from cafe.core.tracking.reid import ReID
from cafe.core.tracking.runtime_io import open_csv
from cafe.core.video import GridWriter, open_frames, prefetch, source_times

UPDATE_EVERY = 10  # kare; kararların yeniden verilme sıklığı
_MODELS = {}


def models(device):
    """Modeller bir kez yüklenir, oturumlar arasında paylaşılır."""
    if not _MODELS:
        _MODELS["pose"] = YOLO(str(config.POSE_MODEL))
        _MODELS["reid"] = ReID(device, None)
        _MODELS["xreid"] = ReID(device, config.XCAM_REID_MODEL) if config.XCAM_REID_MODEL.is_file() else None
        _MODELS["group"] = load_groupnet(config.GROUPNET_MODEL)
    return _MODELS


class Session:
    def __init__(self, clip, ids=METHODS[0]):
        self.clip, self.seq, self.cams = clip, clip["seq"], list(clip["cams"])
        self.times = source_times(self.seq)
        self.duration = self.times[-1] + 1 / config.FPS
        self.started = time.time()
        self.run, self.log = RunState(), FrameLog()
        self.broadcast = Broadcaster(self.run, self.times)
        self.link = IdLink(ids, clip, self.run, self.log, self._id_process_failed)
        self.composer = FrameComposer(clip, self.times, self.duration, self.run, self.log, self.link)
        self.id_log = config.OUT_DIR / "live_ids" / f"{self.seq}_{uuid4().hex}.csv"
        self.video_path = config.OUT_DIR / "live_ids" / f".{uuid4().hex}.mp4"
        self.final, self.saved = {"status": "waiting", "step": ""}, {"status": "none", "id": None}
        self.plan = self.spots = self.tracker = None

    def start(self):
        threading.Thread(target=self._work, daemon=True).start()
        self.broadcast.start()

    def stop(self):
        self.run.stop_event.set()
        self.link.terminate()
        self.broadcast.wake()

    def pause(self, on):
        """İşlemeyi ve yayını birlikte durdurur / sürdürür."""
        self.run.paused.set() if on else self.run.paused.clear()

    def snapshot(self):
        return self.broadcast.snapshot()

    def info(self):
        run = self.run
        return {"paused": run.paused.is_set(), "session": self.saved, "spots": self.spots, "clip": self.clip.get("id"),
                "lag_frames": run.lag, "status": run.status, "error": run.error, "seq": self.seq,
                "processed": run.processed, "total": len(self.times), "emitted": run.emitted, "plan": self.plan,
                "timing": {k: round(v, 1) for k, v in list(run.timing.items())},
                "elapsed": round(time.time() - self.started, 1), "final": self.final,
                "ids": {**self.link.info(), "log": str(self.id_log)}}

    def _id_process_failed(self, details):
        self.run.status, self.run.error = "error", details.strip().splitlines()[-1] + "\n" + details
        self.run.stop_event.set()
        self.broadcast.wake()

    def _work(self):
        try:
            try:
                self._run()
            finally:
                self.link.close()
            if not self.run.stop_event.is_set():
                self.broadcast.finish()
        except Exception as exc:  # noqa: BLE001
            self.run.status, self.run.error = "error", f"{exc}\n{traceback.format_exc()}"
            self.broadcast.finish()
            self.video_path.unlink(missing_ok=True)
            return
        self._save()
        if self.link.direct:  # kayıtlı çevrimdışı sonuçların üzerine yazılmaz
            self.final = {"status": "done", "step": "", "kept": True}
        elif not self.run.stop_event.is_set():
            try:
                finalize.finalize(self)
            except Exception as exc:  # noqa: BLE001
                self.final = {"status": "error", "step": str(exc), "error": traceback.format_exc()}

    def _save(self):
        """Biten oturumun tamamını, yarıda durdurulanın yayınlanan kısmını kaydeder."""
        last = (self.broadcast.state or {}).get("frame", 0) if self.run.stop_event.is_set() else self.run.emitted
        self.saved = {"status": "saving", "id": None}
        try:
            sid = recording.save(self, last)
            self.saved = {"status": "ready" if sid else "short", "id": sid}
        except Exception as exc:  # noqa: BLE001
            self.saved = {"status": "error", "id": None, "error": f"{exc}\n{traceback.format_exc()}"}
        finally:
            self.video_path.unlink(missing_ok=True)

    def _setup(self, stack, video, id_writer):
        cams, seq = self.cams, self.seq
        self.frames = open_frames(stack, seq, cams, {})
        first = next(self.frames)
        self.sizes = {c: list(im.shape[1::-1]) for c, im in zip(cams, first[1])}
        self.rig = load_sequence_rig(config.seq_config(seq, "cameras"), config.seq_config(seq, "tables"), seq, cams,
                                     self.sizes)
        self.areas = zones.load_sequence(seq, cams, self.sizes)
        self.device = 0 if torch.cuda.is_available() else "cpu"
        loaded = models(self.device)
        self.tracker = FrameTracker(cams, self.times, self.sizes, self.rig, self.areas, self.device, loaded, self.log,
                                    self.link.send)
        self.link.start(self.sizes, bool(staff.load_registry(staff.venue_of(seq))["people"]))
        multi_queue = sum(bool(self.areas[c].get("queue")) for c in cams) > 1
        self.decisions = DecisionMaker(cams, self.run, self.log, self.link, self.tracker, loaded["group"], multi_queue)
        all_tables = sorted({t for c in cams for t in self.rig.tables[c].values()})
        self.composer.setup(self.sizes, all_tables, self.decisions, video, id_writer)
        self.spots = build.table_spots(seq, cams, self.sizes)
        self.plan = plan.geometry(seq, cams, self.sizes)
        return first, loaded["pose"], loaded["reid"]

    def _infer(self, frames, pose, reid):
        """Kareler, tespitler ve küçük paneller; poz ve ReID iki ayrı iş parçacığında, takiple üst üste çalışır."""
        cams, timing = self.cams, self.run.timing

        def detect(item):
            t0 = time.perf_counter()
            found = detect_many(pose, item[1], config.IMGSZ, self.device, [self.areas[c] for c in cams])
            timing["pose"] += time.perf_counter() - t0
            return found

        def embed(item):
            (_, images), found = item
            t0 = time.perf_counter()
            embs = reid.many(images, [d for d, _ in found])
            small = [cv2.resize(im, PANE, interpolation=cv2.INTER_AREA) for im in images]
            timing["reid"] += time.perf_counter() - t0
            return {c: (f, e) for c, f, e in zip(cams, found, embs)}, small

        return ((item, out) for (item, _), out in prefetch(prefetch(frames, detect), embed))

    def _decide_loop(self, tracking_done):
        done = 0
        while not self.run.stop_event.is_set():
            last = self.link.numbered()
            if last - done >= UPDATE_EVERY:
                self.decisions.decide(last)
                done = last
            elif tracking_done.is_set():
                return
            else:
                time.sleep(.02)

    def _emit_loop(self, decided):
        """İşlenen kareyi sabit gecikmeyle geriden izler; kesit bitince kalan kareler hemen çıkar."""
        run, f = self.run, 1
        while not run.stop_event.is_set():
            if f <= min(run.processed - run.lag, self.link.fixed()) or (decided.is_set() and f <= run.processed):
                self.broadcast.put(self.composer.compose(f))
                f += 1
            elif decided.is_set():
                return
            else:
                time.sleep(.01)

    def _run(self):
        run = self.run
        with ExitStack() as stack:
            self.id_log.parent.mkdir(parents=True, exist_ok=True)
            id_writer = open_csv(stack, self.id_log.parent, self.id_log.name, LOG_HEADER)
            video = GridWriter(self.video_path, self.times)
            stack.callback(video.close)
            first, pose, reid = self._setup(stack, video, id_writer)
            stack.callback(self.tracker.close)  # kapanmayan iş parçacığı oturumu bellekte tutar
            run.status = "running"
            stream = self._infer(chain([first], self.frames), pose, reid)
            tracking_done, decided = threading.Event(), threading.Event()
            deciding = threading.Thread(target=self._decide_loop, args=(tracking_done,), daemon=True)
            emitting = threading.Thread(target=self._emit_loop, args=(decided,), daemon=True)
            deciding.start()
            emitting.start()

            def drain():  # yarıda durdurulunca iş parçacıkları dosyalar kapanmadan biter
                if run.stop_event.is_set():
                    deciding.join(20)
                    emitting.join(20)
                    self.tracker.wait_for_evidence()
            stack.callback(drain)
            for (idx, images), (batch, small) in stream:
                run.wait_if_paused()
                if run.stop_event.is_set():
                    return
                t0 = time.perf_counter()
                self.tracker.track(idx, images, batch)
                self.log.panes[idx] = small
                run.processed = idx
                run.recent.append(time.monotonic())
                run.timing["track"] += time.perf_counter() - t0
            if self.link.direct:
                self.link.send(("end",))
                while self.link.fixed() < run.processed and not run.stop_event.is_set():
                    time.sleep(.02)
                if run.stop_event.is_set():
                    return
            tracking_done.set()
            deciding.join()
            self.tracker.wait_for_evidence()
            self.decisions.decide(run.processed, final=True)
            decided.set()
            emitting.join()
            self.link.send(("stop",))
