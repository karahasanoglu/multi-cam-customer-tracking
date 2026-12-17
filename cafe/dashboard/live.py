"""Canlı işleme: bir kesitin dört kamerası kare kare işlenir, sonuç LAG_SEC gecikmeyle gerçek zamanda yayınlanır.

Kare başına (cafe/multicam/run.py'nin ilk geçişiyle aynı adımlar): toplu pose ve ReID, kamera başına yerel takip ve
duruş, sahne (masa), kameralar arası çevrimiçi ortak kimlik (WorldTracker) ve kanıt (omuz yüksekliği için).
Kararlar çevrimdışı kurallarla, son WINDOW_SEC saniyelik pencere üzerinde UPDATE_EVERY karede bir yeniden verilir
(cafe/multicam/table_stats.py: çoğunluk duruşu, masa oyu, en kısa oturuş 5 sn, en kısa bekleme 8 sn; grup aktivitesi
cafe/multicam/activity.py ile aynı model, kişi ve masa birleştirmesi, ortalı yumuşatma ve en kısa parça). Bir kare
LAG_SEC saniye sonra, kararlar o kadar ileriyi görmüşken çizilir ve yayınlanır; çıkan görüntü ve durum (masalar,
masada / kuyrukta olan kişiler, uyarılar, kat planı) tarayıcıya gider (cafe/dashboard/serve.py).

Ekrandaki numaralar ayrı süreçte çalışan pencereli kimlik düzeltmesinden gelir (cafe/dashboard/live_ids.py; durum ve
açık sorun: docs/live.md). Kesit bitince kesin sonuç aynı çalıştırmanın topladıklarından (kayıtlar, kanıt,
keypoint'ler) üretilir, kareler yeniden işlenmez: bütün kesite bakan kimlik kümelemesi ve personel birleştirmesi
(cafe/multicam/run.py finalize), masa / kuyruk istatistikleri, grup aktivitesi ve sonuç videosu
(cafe/multicam/activity.py), dashboard verisi (cafe/dashboard/build.py)."""
import multiprocessing as mp
import queue
import threading
import time
import traceback
from collections import defaultdict, deque
from contextlib import ExitStack
from itertools import chain
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from cafe import config
from cafe.activity.features.features import HALF, clip_features
from cafe.activity.features.windows import CENTER, MIN_MATCHED, N_BASE, W
from cafe.activity.grouping.common import CLASSES, load_groupnet, normalize
from cafe.dashboard import live_ids, plan
from cafe.multicam import activity as act
from cafe.multicam import overlay, staff, table_stats, tracklet_ids
from cafe.multicam import run as mrun
from cafe.multicam.camera_model import load_sequence_rig, table_conflicts, table_plan_centres
from cafe.multicam.run import compose_panes, open_frames, prefetch, source_times, zone_of
from cafe.multicam.world_tracking import SETTINGS, WorldTracker, observe
from cafe.tracking import zones
from cafe.tracking.common import Scene, detect_many
from cafe.tracking.draw import draw_label
from cafe.tracking.reid import ReID
from cafe.tracking.run import make_step
from cafe.tracking.runtime_io import staging_directory, write_metadata

LAG_SEC = 10.0      # yayın gecikmesi; kararlar bu kadar ileriyi görür
WINDOW_SEC = 30.0   # karar penceresi
UPDATE_EVERY = 10   # kare; kararların yeniden verilme sıklığı
PROB_LAG = 10       # kare; masa aktivite olasılığı bu kadar ileriyi gören durumla hesaplanır
LABEL_SPAN = (40, 20)  # kare; yayınlanan karenin masa etiketi bu aralıktaki olasılıklardan (geri, ileri)
PERSON_MEMORY_SEC = 2.0  # kişi bu kadar görünmezse listeden düşer
PANE = (768, 432)
COLS = ["frame", "time_sec", "camera", "local_id", "global_id", "local_table", "shared_table", "posture", "zone",
        "x1", "y1", "x2", "y2"]

_MODELS = {}


def models(device):
    """Modeller bir kez yüklenir, oturumlar arasında paylaşılır."""
    if not _MODELS:
        from ultralytics import YOLO
        _MODELS["pose"] = YOLO(str(config.POSE_MODEL))
        _MODELS["reid"] = ReID(device, None)
        _MODELS["xreid"] = ReID(device, config.XCAM_REID_MODEL) if config.XCAM_REID_MODEL.is_file() else None
        _MODELS["group"] = load_groupnet(config.GROUPNET_MODEL)
    return _MODELS


class Session:
    def __init__(self, clip):
        self.clip, self.seq, self.cams = clip, clip["seq"], list(clip["cams"])
        self.times = source_times(self.seq)
        self.total = len(self.times)
        self.duration = self.times[-1] + 1 / config.FPS
        self.lag = round(LAG_SEC * config.FPS)
        self.window = round(WINDOW_SEC * config.FPS)
        self.status, self.error, self.processed, self.emitted = "starting", None, 0, 0
        self.started = time.time()
        self.stop_event = threading.Event()
        self.cond = threading.Condition()
        self.jpeg, self.state, self.version = None, None, 0
        self.out = queue.Queue(maxsize=self.lag * 3)
        # kare kayıtları
        self.rows, self.row_start = [], {}          # COLS satırları; kare -> ilk satır indeksi
        self.kp, self.pos, self.frame_entries = {}, {}, {}
        self.panes = {}
        # kararlar
        self.decisions = {}                         # kare -> {gid: (durum, masa)}
        self.ids = live_ids.IdView()               # kesin kimlik turlarından ekrandaki numaralar
        self.h, self.vis = {}, {}                   # (kare, kamera, yerel) -> gömme, görünürlük
        self.emb_done, self.prob_done = 0, 0
        self.tprob = defaultdict(dict)              # masa -> kare -> olasılık
        # yayın durumu
        self.table_last, self.table_full = {}, {}
        self.person = {}                            # gid -> [durum, masa, başlangıç sn, son görülme sn]
        self.alerts, self.alert_id = deque(maxlen=30), 0
        self.series = []
        self.seen_ids = set()
        self.timing = defaultdict(float)
        # kesin sonuç için (cafe/multicam/run.py finalize)
        self.occupancies, self.seated = {}, {}
        self.cut_detector, self.scene_cuts = tracklet_ids.CutDetector(), []
        self.final = {"status": "waiting", "step": ""}

    # ---------------------------------------------------------------------------------------------------------------
    def start(self):
        threading.Thread(target=self._work, daemon=True).start()
        threading.Thread(target=self._pace, daemon=True).start()

    def stop(self):
        self.stop_event.set()
        proc = getattr(self, "id_proc", None)
        if proc is not None and proc.is_alive():
            proc.terminate()
        with self.cond:
            self.cond.notify_all()

    def snapshot(self):
        with self.cond:
            return self.version, self.jpeg, self.state

    # ---------------------------------------------------------------------------------------------------------------
    def _work(self):
        try:
            self._run()
            if not self.stop_event.is_set():
                self.out.put(None)
        except Exception as exc:  # noqa: BLE001 - durum arayüze iletilir
            self.status, self.error = "error", f"{exc}\n{traceback.format_exc()}"
            self.out.put(None)
            return
        if not self.stop_event.is_set():
            try:
                self._finalize()
            except Exception as exc:  # noqa: BLE001
                self.final = {"status": "error", "step": str(exc), "error": traceback.format_exc()}

    def _setup(self, stack):
        cams, seq = self.cams, self.seq
        self.frames = open_frames(stack, SimpleNamespace(seq=seq), cams, {})
        first = next(self.frames)
        self.sizes = {c: list(im.shape[1::-1]) for c, im in zip(cams, first[1])}
        self.rig = load_sequence_rig(config.seq_config(seq, "cameras"), config.seq_config(seq, "tables"), seq, cams,
                                     self.sizes)
        self.areas = {}
        for c in cams:
            path = config.zones_path(seq, c)
            self.areas[c] = zones.load(path if path.is_file() else None, self.sizes[c])
        self.device = 0 if torch.cuda.is_available() else "cpu"
        m = models(self.device)
        self.net, self.mean, self.std = m["group"]
        self.xreid = m["xreid"]
        pair = (m["pose"], m["reid"])
        self.steps = {c: make_step(self.device, config.FPS, self.areas[c], config.IMGSZ, with_embeddings=True,
                                   models=pair) for c in cams}
        self.scenes = {c: Scene(self.areas[c], config.FPS) for c in cams}
        self.matcher = WorldTracker(cams, self.rig.projections, config.FPS)
        self.evidence = tracklet_ids.Evidence(cams, self.rig.projections, self.sizes, lens=self.rig.lens)
        # kanıt (üçgenleme, temiz görünüşler) ayrı iş parçacığında: yalnız omuz yüksekliği ve personel kararı okur
        self.ev_lock, self.ev_queue = threading.Lock(), queue.Queue()

        def collect():
            while True:
                item = self.ev_queue.get()
                if item is None:
                    return
                with self.ev_lock:
                    self.evidence.add(*item)
                self.ev_queue.task_done()
        threading.Thread(target=collect, daemon=True).start()
        self.registry = staff.load_registry(staff.venue_of(seq))
        # kesin kimlik adımı ayrı süreçte (cafe/dashboard/live_ids.py)
        ctx = mp.get_context("spawn")
        self.id_in, self.id_out = ctx.Queue(), ctx.Queue()
        self.id_proc = ctx.Process(target=live_ids.worker, daemon=True,
                                   args=(self.id_in, self.id_out, seq, cams, self.sizes, self.clip.get("overrides", {})))
        self.id_proc.start()
        threading.Thread(target=self._receive_ids, daemon=True).start()
        self.multi_queue = sum(bool(self.areas[c].get("queue")) for c in cams) > 1
        self.scale = {c: PANE[0] / self.sizes[c][0] for c in cams}
        self.polygons = {c: overlay.table_polygons(self.areas[c], self.rig.tables[c], self.scale[c]) for c in cams}
        self.all_tables = sorted({t for c in cams for t in self.rig.tables[c].values()})
        self.plan = plan.geometry(seq, cams, self.sizes)
        return first, pair

    def _run(self):
        cams = self.cams
        with ExitStack() as stack:
            first, (pose, reid) = self._setup(stack)
            self.status = "running"

            # İki aşamalı ön işleme, ikisi de ayrı iş parçacığında ve üst üste: poz, sonra ReID ve küçük paneller.
            def detect(item):
                t0 = time.perf_counter()
                found = detect_many(pose, item[1], config.IMGSZ, self.device, [self.areas[c] for c in cams])
                self.timing["pose"] += time.perf_counter() - t0
                return found

            def embed(item):
                (_, images), found = item
                t0 = time.perf_counter()
                embs = reid.many(images, [d for d, _ in found])
                small = [cv2.resize(im, PANE, interpolation=cv2.INTER_AREA) for im in images]
                self.timing["reid"] += time.perf_counter() - t0
                return {c: (f, e) for c, f, e in zip(cams, found, embs)}, small

            stream = ((item, out) for (item, _), out in prefetch(prefetch(chain([first], self.frames), detect), embed))

            # Kararlar (masa, sıra, personel, aktivite) ayrı iş parçacığında, son işlenen kareye kadar sürekli yeniden
            # verilir; takip döngüsü onları beklemez.
            tracking_done, final_decision = threading.Event(), threading.Event()

            def decider():
                done = 0
                while not self.stop_event.is_set():
                    last = self.processed
                    if last - done >= UPDATE_EVERY:
                        self._decide(last)
                        done = last
                    elif tracking_done.is_set():
                        return
                    else:
                        time.sleep(.02)
            deciding = threading.Thread(target=decider, daemon=True)
            deciding.start()

            # Yayın (çizim, kat planı, JPEG) da ayrı iş parçacığında: işlenen kareyi LAG kare geriden izler.
            def emitter():
                f = 1
                while not self.stop_event.is_set():
                    if f <= self.processed - self.lag or (final_decision.is_set() and f <= self.processed):
                        self._emit(f)
                        f += 1
                    elif final_decision.is_set():
                        return
                    else:
                        time.sleep(.01)
            emitting = threading.Thread(target=emitter, daemon=True)
            emitting.start()
            for (idx, images), (batch, small) in stream:
                if self.stop_event.is_set():
                    return
                t0 = time.perf_counter()
                self._track(idx, images, batch)
                self.panes[idx] = small
                self.processed = idx
                self.timing["track"] += time.perf_counter() - t0
            tracking_done.set()
            deciding.join()
            self.ev_queue.join()
            self._decide(self.processed, final=True)
            final_decision.set()
            emitting.join()
            self.ev_queue.put(None)
            self.id_in.put(("stop",))

    def _track(self, idx, images, batch):
        """cafe/multicam/run.py ana döngüsünün bir karesi (çevrimiçi kimlikle)."""
        cams, seconds = self.cams, self.times[idx - 1]
        if self.cut_detector.update(images):
            self.scene_cuts.append(idx)
        groups, entries = {}, {}
        results = {c: self.steps[c](idx, frame, *batch[c]) for c, frame in zip(cams, images)}
        if self.xreid is not None:  # kameralar arası görünüş: dört kamera tek toplu geçişte
            cross = self.xreid.many(images, [np.asarray(results[c][0][0], float).reshape(-1, 4) for c in cams])
            results = {c: (results[c][0], e) for c, e in zip(cams, cross)}
        for c, frame in zip(cams, images):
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
                self.kp[(idx, c, int(tid))] = np.asarray(kp, np.float32)
                ubox, ukp = self.rig.cameras[c].undistort_view(box, kp)
                obs.append(observe(tid, ubox, ukp, d[-1], self.rig.tables[c].get(table), emb, cut))
                tables.append(table)
            groups[c] = obs
            entries[c] = [(o.local_id, table, o.shared_table, o.posture, zone_of(self.areas[c], box), box)
                          for o, table, box in zip(obs, tables, boxes)]
        waiting = {c: {local for local, table, _, posture, zone, _ in entries[c]
                       if zone == "queue" and posture == "Standing" and table is None} for c in cams}
        assignments = self.matcher.update(groups, seconds, waiting)
        self.ev_queue.put((idx, groups, waiting))
        self.row_start[idx] = len(self.rows)
        self.frame_entries[idx] = {}
        positions, recs = {}, []
        for c in cams:
            items = []
            for (local, table, shared, posture, zone, box), gid in zip(entries[c], assignments[c]):
                gid = int(gid)
                items.append((int(local), gid, box, len(self.rows)))
                self.rows.append((idx, seconds, c, int(local), gid, table, shared, posture, zone, *map(float, box)))
                recs.append((idx, c, int(local), gid, table, shared, posture, zone, np.asarray(box, float)))
                if gid != tracklet_ids.NO_ID:
                    track = self.matcher.tracks.get(gid)
                    if track is not None:
                        positions[gid] = np.asarray(track.position, float)[:2]
            self.frame_entries[idx][c] = items
        self.pos[idx] = positions
        self.id_in.put(("f", idx, groups, waiting, recs))
        if idx % 10 == 0:
            self.id_in.put(("m", list(self.matcher.relabels), list(self.scene_cuts)))

    # ---------------------------------------------------------------------------------------------------------------
    def _window(self, last):
        first = max(1, last - self.window)
        start = self.row_start[first]
        rows = self.rows[start:]
        df = pd.DataFrame(rows, columns=COLS)
        view = self.ids
        df["raw_gid"] = df.global_id
        df["global_id"] = [view(start + j, r[2], r[3], r[4]) for j, r in enumerate(rows)]
        return df, first

    def _decide(self, last, final=False):
        t0 = time.perf_counter()
        df, first = self._window(last)
        t = df[(df.global_id != 0) & ~df.global_id.isin(self.ids.staff)].copy()
        if t.empty:
            return
        durations = table_stats.frame_durations(t)
        times = t.groupby("frame").time_sec.first().sort_index()
        start, end = float(times.min()), float(times.max() + durations.iloc[-1])
        with self.ev_lock:
            rows = [a for a in self.evidence.rows[-(self.window + 5):] if len(a) and a[0, 0] >= first]
        heights = table_stats.shoulder_heights(t, np.concatenate(rows)) if rows else None
        t, _, seat_rows, _ = table_stats.seats(t, durations, times, start, end, 5.0, heights)
        _, queue_rows = table_stats.queue_sessions(t, durations, times, start, end, act.QUEUE_MIN_SEC, self.multi_queue)
        state = table_stats.state_table(t, times, seat_rows, queue_rows)
        state = state[state.frame > self.emitted]
        for f, g in state.groupby("frame"):
            self.decisions[int(f)] = {int(k): (d, None if pd.isna(m) else int(m))
                                      for k, d, m in zip(g.global_id, g.durum, g.masa)}
        self.timing["stats"] += time.perf_counter() - t0
        t1 = time.perf_counter()
        self._activity(df, last, final)
        self.timing["activity"] += time.perf_counter() - t1

    def _activity(self, df, last, final):
        """Grup aktivitesi: pencereleri tamamlanan satırların gömmeleri, sonra durumu yeterince ileriyi görmüş karelerin
        masa olasılıkları."""
        top = last if final else last - (W - 1 - CENTER)
        if top > self.emb_done:
            xs, keys = [], []
            # zamansal özellikler komşu ±HALF satıra bakar: yeni pencereler için bu kadar bağlam yeter
            context = df[df.frame > self.emb_done - CENTER - HALF - 1]
            for c in self.cams:
                rows = context[context.camera == c]
                if rows.empty:
                    continue
                k = np.stack([self.kp[(f, c, l)] for f, l in zip(rows.frame, rows.local_id)])
                pose = {"track": rows.local_id.to_numpy(), "frame": rows.frame.to_numpy() * act.STEP,
                        "det_box": rows[["x1", "y1", "x2", "y2"]].to_numpy(np.float32), "kpts": k,
                        "matched": np.ones(len(rows), bool)}
                X, M = clip_features(pose)
                x = np.concatenate([X, M[:, N_BASE:].astype(np.float32)], 1)
                vis = act.visibility(k)
                frames = rows.frame.to_numpy()
                for tid in np.unique(pose["track"]):
                    idx = np.where(pose["track"] == tid)[0]
                    idx = idx[np.argsort(frames[idx])]
                    breaks = np.where(np.diff(frames[idx]) != 1)[0] + 1
                    for run in np.split(idx, breaks):
                        padded = np.concatenate([np.full(CENTER, -1), run, np.full(W - 1 - CENTER, -1)])
                        for j in range(len(run)):
                            f = int(frames[run[j]])
                            if not self.emb_done < f <= top:
                                continue
                            sel = padded[j:j + W]
                            if (sel >= 0).sum() < MIN_MATCHED:
                                continue
                            w = np.zeros((W, x.shape[1]), np.float32)
                            w[sel >= 0] = x[sel[sel >= 0]]
                            xs.append(w)
                            keys.append((f, c, int(tid)))
                            self.vis[(f, c, int(tid))] = float(vis[run[j]])
            if xs:
                with torch.no_grad():
                    h = act.embed_all(self.net, torch.tensor(normalize(np.stack(xs), self.mean, self.std)))
                for key, v in zip(keys, h):
                    self.h[key] = v
            self.emb_done = top
        # masa olasılıkları
        upto = last if final else last - PROB_LAG
        if upto <= self.prob_done:
            return
        groups = defaultdict(list)
        for f in range(self.prob_done + 1, upto + 1):
            dec = self.decisions.get(f, {})
            for c, items in self.frame_entries.get(f, {}).items():
                for local, raw, _, i in items:
                    if (f, c, local) not in self.h:
                        continue
                    g = self.ids(i, c, local, raw)
                    d = dec.get(g) if g else None
                    if d and d[0] == "masa":
                        groups[(f, c, d[1])].append((g, (f, c, local)))
        if groups:
            members = list(groups.items())
            probs = act.group_head(self.net, torch.stack([self.h[k] for _, m in members for _, k in m]),
                                   [len(m) for _, m in members])
            person = defaultdict(list)
            for ((f, c, table), m), p in zip(members, probs):
                for g, k in m:
                    person[(f, g, table)].append((p, self.vis[k] * len(m) + 1e-6))
            table_frames = defaultdict(lambda: defaultdict(list))
            for (f, g, table), items in person.items():
                w = np.array([x[1] for x in items])
                table_frames[table][f].append((np.stack([x[0] for x in items]) * w[:, None]).sum(0) / w.sum())
            for table, by_frame in table_frames.items():
                for f, ps in by_frame.items():
                    self.tprob[table][f] = np.mean(ps, 0)
        self.prob_done = upto

    def _table_label(self, table, f):
        probs = self.tprob.get(table, {})
        frames = [k for k in range(f - LABEL_SPAN[0], f + LABEL_SPAN[1] + 1) if k in probs]
        if not frames:
            return None
        # olasılığı henüz hesaplanmamış karede en yakın hesaplanmış karenin etiketi
        at = f if f in probs else min(frames, key=lambda k: abs(k - f))
        k, p = act.table_labels(frames, [probs[k] for k in frames])[at]
        return CLASSES[k], round(float(p), 2)

    # ---------------------------------------------------------------------------------------------------------------
    def _emit(self, f):
        t0 = time.perf_counter()
        now = self.times[f - 1]
        dec = self.decisions.get(f)
        if dec is None:  # karar iş parçacığı bu kareye henüz yetişmediyse son karar
            earlier = [k for k in list(self.decisions) if k < f]
            dec = self.decisions[max(earlier)] if earlier else {}
        staff_ids = self.ids.staff
        raw_to = {}  # çevrimiçi kimlik -> numara (kat planı konumu için)
        # masalar: dolu = masada en az bir kişi; son kişi gittikten TABLE_EMPTY_SEC sonra boş (istatistikle aynı kural)
        counts = defaultdict(int)
        for d, m in dec.values():
            if d == "masa":
                counts[m] += 1
        tables = []
        for table in self.all_tables:
            if counts[table]:
                self.table_last[table] = now
            full = table in self.table_last and now - self.table_last[table] < config.TABLE_EMPTY_SEC
            before = self.table_full.get(table)
            if before is not None and before != full:
                self.alert_id += 1
                self.alerts.append({"id": self.alert_id, "t": round(now, 1), "table": table,
                                    "kind": "full" if full else "empty"})
            self.table_full[table] = full
            label = self._table_label(table, f) if counts[table] else None
            tables.append({"id": table, "full": full, "count": counts[table],
                           "activity": label[0] if label else None, "prob": label[1] if label else None})
        occupied = {t["id"] for t in tables if t["full"]}
        labels = {t["id"]: t for t in tables}
        # kişiler
        present = set()
        panes = []
        for ci, c in enumerate(self.cams):
            pane = self.panes.pop(f)[ci] if ci == len(self.cams) - 1 else self.panes[f][ci]
            pane = pane.copy()
            overlay.draw_tables(pane, self.polygons[c], occupied)
            k = self.scale[c]
            for local, raw, box, i in self.frame_entries[f].get(c, []):
                g = self.ids(i, c, local, raw)
                self.ids.mark(i, g)
                if g and raw:
                    raw_to[raw] = g
                b = [v * k for v in box]
                if g in staff_ids:
                    overlay.draw_box(pane, b, "Personel", act.COLORS["Personel"])
                    continue
                if not g:
                    overlay.draw_box(pane, b, "", act.COLORS[None])
                    continue
                present.add(g)
                d, m = dec.get(g, ("diger", None))
                if d == "masa":
                    a = labels.get(m, {}).get("activity")
                    overlay.draw_box(pane, b, f"G{g} M{m}" + (f" {a}" if a else ""), act.COLORS.get(a, act.COLORS[None]))
                elif d == "kuyruk":
                    overlay.draw_box(pane, b, f"G{g} Sirada", act.COLORS["Queueing"])
                else:
                    overlay.draw_box(pane, b, f"G{g}", act.COLORS["Other"])
            draw_label(pane, f"cam{c}", 6, 24, (50, 50, 50))
            panes.append(pane)
        for g in present:
            d, m = dec.get(g, ("diger", None))
            p = self.person.get(g)
            if p is None or p[0] != d or p[1] != m:
                self.person[g] = [d, m, now, now]
            else:
                p[3] = now
        for g in list(self.person):
            if now - self.person[g][3] > PERSON_MEMORY_SEC:
                del self.person[g]
        self.seen_ids |= present
        people = sorted(({"id": g, "state": d, "table": m, "since": round(s, 1), "elapsed": round(now - s, 1)}
                         for g, (d, m, s, last) in self.person.items() if d in ("masa", "kuyruk")),
                        key=lambda p: (p["state"] != "kuyruk", -p["elapsed"]))
        # kat planı: dünya izinin konumu, ±4 karelik medyan
        positions = []
        for g in present:
            pts = [xy for k in range(f - 4, f + 5) for r, xy in self.pos.get(k, {}).items() if raw_to.get(r) == g]
            if pts:
                x, y = np.median(pts, 0)
                positions.append([g, round(float(x), 2), round(float(y), 2), dec.get(g, ("diger", None))[0]])
        grid = compose_panes(panes)
        ok, jpeg = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 78])
        n_full = len(occupied)
        self.series.append([round(now, 1), n_full, len(self.seen_ids),
                            sum(p["state"] == "kuyruk" for p in people)])
        state = {"clip": self.clip.get("id"), "seq": self.seq, "frame": f, "t": round(now, 2),
                 "duration": round(self.duration, 2), "processed": self.processed, "total": self.total,
                 "tables": tables, "people": people, "positions": positions, "alerts": list(self.alerts),
                 "present": len(present), "unique": len(self.seen_ids),
                 "seated": sum(d == "masa" for d, _ in (dec.get(g, ("diger", None)) for g in present)),
                 "queue": sum(p["state"] == "kuyruk" for p in people), "occupied": n_full,
                 "series": self.series[-1]}
        # bellek: yayınlanan karenin eski kayıtları
        old = f - self.window - 10
        for store in (self.decisions, self.pos, self.frame_entries):
            store.pop(old, None)
        self.emitted = f
        self.timing["emit"] += time.perf_counter() - t0
        self.out.put((now, jpeg.tobytes() if ok else None, state))

    def _pace(self):
        """Yayın: kareler kaynak zamanında, ilk kare hazır olduğunda başlayarak."""
        clock = None
        while not self.stop_event.is_set():
            try:
                item = self.out.get(timeout=.5)
            except queue.Empty:
                continue
            if item is None:
                if self.status != "error":
                    self.status = "finished"
                with self.cond:
                    self.version += 1
                    if self.state:
                        self.state = {**self.state, "status": self.status}
                    self.cond.notify_all()
                return
            now, jpeg, state = item
            if clock is None:
                clock = time.monotonic() - now
            wait = clock + now - time.monotonic()
            if wait > 0:
                self.stop_event.wait(wait)
            else:
                clock -= wait  # işleme geride kaldıysa yayın da kayar, sonradan hızlanmaz
            state["status"] = self.status
            state["lag"] = round(self.processed / config.FPS - now, 1) if self.processed else None
            with self.cond:
                self.jpeg, self.state = jpeg, state
                self.version += 1
                self.cond.notify_all()

    # ---------------------------------------------------------------------------------------------------------------
    def _finalize(self):
        """Kesin sonuç: canlı çalıştırmanın kayıtları, kanıtı ve keypoint'leriyle (kareler yeniden işlenmez) kimlikler
        bütün kesit üzerinden düzeltilir, personel birleştirilir; sonra istatistik, grup aktivitesi, sonuç videosu ve
        dashboard verisi. Ayarlar ve çıktı klasörü cafe/dashboard/prepare.py ile aynı."""
        from cafe.dashboard import build, prepare

        def step(name):
            if self.stop_event.is_set():
                raise RuntimeError("durduruldu")
            self.final = {"status": "running", "step": name}

        step("Kimlikler bütün kesit üzerinden düzeltiliyor")
        seq, cams = self.seq, self.cams
        target = prepare.run_dir(self.clip)
        folder = staging_directory(target)
        cameras = config.seq_config(seq, "cameras")
        xcam = config.XCAM_REID_MODEL if config.XCAM_REID_MODEL.is_file() else None
        conflicts = table_conflicts({c: table_plan_centres(self.areas[c].get("table", {}), self.rig.cameras[c])
                                     for c in cams}, self.rig.tables)
        overrides = self.clip.get("overrides", {})
        saved = {k: getattr(tracklet_ids, k) for k in overrides}
        try:
            for k, v in overrides.items():
                setattr(tracklet_ids, k, v)
            model = tracklet_ids.load_model("llr")
            cfg = tracklet_ids.ClusterConfig.from_globals()
            details = dict(sequence=seq, cameras=cams, calibration=str(cameras), reid=str(config.REID_MODEL),
                           xcam_reid=str(xcam) if xcam else None, id_mode="offline", output_lag_frames=None,
                           id_method="tracklet", pair_model="llr", cluster_config=cfg.to_dict(), settings=SETTINGS,
                           frames=0, fps=config.FPS, table_conflicts=conflicts, videos={},
                           device="cuda" if self.device == 0 else "cpu", status="running", source="live")
            write_metadata(folder, details)
            records = [(r[0], r[2], r[3], r[4], r[5], r[6], r[7], r[8], np.asarray(r[9:13])) for r in self.rows]
            keypoints = [(f, c, l, k) for (f, c, l), k in self.kp.items()]
            shown_ids, counts = set(), {"rows": 0}
            try:
                mrun.finalize(folder, seq, cams, {}, self.processed, records, keypoints, self.evidence, self.matcher,
                              self.scene_cuts, self.occupancies, self.seated, self.times, self.rig, self.areas,
                              self.sizes, details, model, cfg, shown_ids, counts)
            except BaseException as exc:
                details.update(status="failed", error=str(exc))
                write_metadata(folder, details)
                raise
            step("Masa ve sıra istatistikleri")
            mrun.complete(folder, target, details, shown_ids, counts, self.matcher, self.scene_cuts)
        finally:
            for k, v in saved.items():
                setattr(tracklet_ids, k, v)
        step("Grup aktivitesi ve sonuç videosu")
        prepare.activity(target)
        step("Dashboard verisi")
        build.build_one(target)
        self.final = {"status": "done", "step": ""}

    def _receive_ids(self):
        """Kimlik turlarının sonuçları (ayrı süreçten)."""
        while not self.stop_event.is_set():
            try:
                msg = self.id_out.get(timeout=.5)
            except queue.Empty:
                continue
            if msg[0] == "ids":
                _, offset, n, frame, ids, staff_ids, secs = msg
                rows = self.rows[offset:offset + n]
                self.ids.update(offset, [(r[2], r[3]) for r in rows], [r[4] for r in rows], ids, staff_ids, frame)
                self.timing["ids"] += secs

    def info(self):
        return {"status": self.status, "error": self.error, "seq": self.seq, "processed": self.processed,
                "total": self.total, "emitted": self.emitted, "plan": self.plan if hasattr(self, "plan") else None,
                "timing": {k: round(v, 1) for k, v in self.timing.items()},
                "elapsed": round(time.time() - self.started, 1), "final": self.final,
                "ids": {"rounds": self.ids.rounds, "frame": self.ids.frame}}
