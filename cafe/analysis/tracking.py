"""Bir karenin takibi: kamera başına yerel iz, duruş ve masa; kameralar arası çevrimiçi kimlik ve kanıt."""
import queue
import threading

import numpy as np

from cafe import config
from cafe.core.multicam import tracklet_ids
from cafe.core.multicam.world_tracking import WorldTracker, observe
from cafe.core.tracking.common import Scene
from cafe.core.tracking.step import make_step
from cafe.core.tracking.zones import zone_of


class FrameTracker:
    def __init__(self, cams, times, sizes, rig, areas, device, models, log, send):
        """send: kimlik sürecine mesaj gönderir (id_link.IdLink.send)."""
        self.cams, self.times, self.sizes, self.rig, self.areas = cams, times, sizes, rig, areas
        self.log, self.send, self.xreid = log, send, models["xreid"]
        pair = models["pose"], models["reid"]
        self.steps = {c: make_step(device, config.FPS, areas[c], config.IMGSZ, with_embeddings=True, models=pair)
                      for c in cams}
        self.scenes = {c: Scene(areas[c], config.FPS) for c in cams}
        self.matcher = WorldTracker(cams, rig.projections, config.FPS)
        self.evidence = tracklet_ids.Evidence(cams, rig.projections, sizes, lens=rig.lens)
        self.evidence_lock, self._pending = threading.Lock(), queue.Queue()
        self.occupancies, self.seated = {}, {}
        self.cut_detector, self.scene_cuts = tracklet_ids.CutDetector(), []
        threading.Thread(target=self._collect, daemon=True).start()

    def _collect(self):
        while True:
            item = self._pending.get()
            if item is None:
                return
            with self.evidence_lock:
                self.evidence.add(*item)
            self._pending.task_done()

    def wait_for_evidence(self):
        self._pending.join()

    def close(self):
        self._pending.put(None)

    def track(self, idx, images, batch):
        cams, log, seconds = self.cams, self.log, self.times[idx - 1]
        if self.cut_detector.update(images):
            self.scene_cuts.append(idx)
        groups, entries = {}, {}
        results = {c: self.steps[c](idx, frame, *batch[c]) for c, frame in zip(cams, images)}
        if self.xreid is not None:
            cross = self.xreid.many(images, [np.asarray(results[c][0][0], float).reshape(-1, 4) for c in cams])
            results = {c: (results[c][0], e) for c, e in zip(cams, cross)}
        for c in cams:
            result, embeddings = results[c]
            boxes, ids, _, kpts, decisions, merges, expired = result
            self.matcher.remap(c, merges, expired)
            people, occupancy = self.scenes[c].update(idx, *result, None, None, (idx, (idx - 1) / config.FPS))
            self.occupancies[(idx, c)] = occupancy
            self.seated[(idx, c)] = [(tid, table) for _, tid, _, _, table in people if table]
            obs, tables = [], []
            for box, tid, kp, d, emb in zip(boxes, ids, kpts, decisions, embeddings):
                table = None if tid in self.scenes[c].staff else self.scenes[c].tables[tid].table
                cut = tracklet_ids.at_border(box, self.sizes[c])
                log.keypoints[(idx, c, int(tid))] = np.asarray(kp, np.float32)
                ubox, ukp = self.rig.cameras[c].undistort_view(box, kp)
                obs.append(observe(tid, ubox, ukp, d[-1], self.rig.tables[c].get(table), emb, cut))
                tables.append(table)
            groups[c] = obs
            entries[c] = [(o.local_id, table, o.shared_table, o.posture, zone_of(self.areas[c], box), box)
                          for o, table, box in zip(obs, tables, boxes)]
        waiting = {c: {local for local, table, _, posture, zone, _ in entries[c]
                       if zone == "queue" and posture == "Standing" and table is None} for c in cams}
        assignments = self.matcher.update(groups, seconds, waiting)
        self._pending.put((idx, groups, waiting))
        records = self._record(idx, seconds, entries, assignments)
        self.send(("f", idx, groups, waiting, records))
        if idx % 10 == 0:
            self.send(("m", list(self.matcher.relabels), list(self.scene_cuts)))

    def _record(self, idx, seconds, entries, assignments):
        log = self.log
        log.row_start[idx] = len(log.rows)
        log.entries[idx] = {}
        records = []
        for c in self.cams:
            items = []
            for (local, table, shared, posture, zone, box), gid in zip(entries[c], assignments[c]):
                gid = int(gid)
                items.append((int(local), gid, box, len(log.rows)))
                log.rows.append((idx, seconds, c, int(local), gid, table, shared, posture, zone, *map(float, box)))
                log.row_staff.append(local in self.scenes[c].staff)
                records.append((idx, c, int(local), gid, table, shared, posture, zone, np.asarray(box, float)))
            log.entries[idx][c] = items
        return records
