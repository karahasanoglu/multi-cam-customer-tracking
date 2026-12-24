import argparse
import itertools
from contextlib import ExitStack
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from boxmot import DeepOcSort
from boxmot.trackers.deepocsort.config import DeepOcSortConfig

from cafe import config
from cafe.core.tracking import zones
from cafe.core.tracking.draw import draw_info, draw_person
from cafe.core.tracking.reid import Relinker
from cafe.core.tracking.runtime_io import open_csv, open_source, publish, staging_directory, write_metadata

EDGE_PX, EDGE_RATIO = 3, 0.1   # yan kenara bu kadar yakın ve eni boyunun bu oranından dar kutu atılır


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="F_s01")
    parser.add_argument("--cam", type=int, default=5)
    parser.add_argument("--video", help="veri seti yerine bir video dosyası işle")
    parser.add_argument("--zones", type=Path, help="video için bölge JSON dosyası")
    parser.add_argument("--debug-decisions", action="store_true", help="karar ayrıntılarını decisions.csv dosyasına yaz")
    parser.add_argument("--imgsz", type=int, default=config.IMGSZ)
    parser.add_argument("--show", action="store_true", help="işlenen kareleri pencerede göster")
    return parser.parse_args()


def edge_sliver(box, width):
    """Karenin yan kenarında ince bir şerit olarak kalan kişi: kim olduğu ve ne yaptığı anlaşılmaz, çizilmez."""
    x1, y1, x2, y2 = box
    return (x1 <= EDGE_PX or x2 >= width - 1 - EDGE_PX) and x2 - x1 < EDGE_RATIO * (y2 - y1)


def detect(model, frame, imgsz, device, areas):
    """Dönüş: (N, 6) kutu, skor, sınıf ve (N, 17, 3) keypoint."""
    result = model.predict(frame, conf=config.POSE_CONF, imgsz=imgsz, device=device, verbose=False)[0]
    dets = result.boxes.data.cpu().numpy().astype(np.float32).reshape(-1, 6)
    kpts = result.keypoints.data.cpu().numpy() if len(dets) else np.zeros((0, 17, 3), np.float32)
    keep = np.array([not zones.in_mirror(areas, b[:4]) and not edge_sliver(b[:4], frame.shape[1]) for b in dets], dtype=bool)
    return dets[keep], kpts[keep]


def detect_many(model, frames, imgsz, device, areas):
    """detect() for several frames (one per camera) in one batched forward pass. areas: one zone set per frame."""
    results = model.predict(list(frames), conf=config.POSE_CONF, imgsz=imgsz, device=device, verbose=False)
    out = []
    for frame, result, area in zip(frames, results, areas):
        dets = result.boxes.data.cpu().numpy().astype(np.float32).reshape(-1, 6)
        kpts = result.keypoints.data.cpu().numpy() if len(dets) else np.zeros((0, 17, 3), np.float32)
        keep = np.array([not zones.in_mirror(area, b[:4]) and not edge_sliver(b[:4], frame.shape[1]) for b in dets], dtype=bool)
        out.append((dets[keep], kpts[keep]))
    return out


class Tracker:
    """Deep OC-SORT (OSNet görünüş vektörleriyle) ve ardından kaybolan track'leri yeniden bağlayan Relinker."""

    def __init__(self, fps, settings=None):
        """settings: Deep OC-SORT ve Relinker ayar dosyası (varsayılan config.DEEPOCSORT)."""
        cfg = yaml.safe_load(Path(settings or config.DEEPOCSORT).read_text(encoding="utf-8"))
        tracker_cfg = dict(cfg["tracker"])
        tracker_cfg["max_age"] = max(1, round(tracker_cfg.pop("max_age_sec") * fps))
        self.tracker = DeepOcSort(DeepOcSortConfig(**tracker_cfg))
        self.relink = Relinker(fps, max_age=tracker_cfg["max_age"], **cfg["relink"])
        self.idx = 0

    def __call__(self, frame, dets, embs):
        """Dönüş: (kutular, skorlar, her track'in tespit indeksi, ID'ler)."""
        self.idx += 1
        tracks = np.asarray(self.tracker._track_detections(dets, frame, embs=embs)).reshape(-1, 8)
        det_idx = tracks[:, 7].astype(int).tolist()
        if any(d < 0 or d >= len(dets) for d in det_idx):
            raise ValueError("BoxMOT geçersiz tespit indeksi döndürdü")
        ids = self.relink(self.idx, [(int(t[4]), t[:4].astype(float), embs[d]) for t, d in zip(tracks, det_idx)])
        return tracks[:, :4].astype(float), tracks[:, 5], det_idx, ids


def counter_standing(areas, boxes, kpts):
    """Bacağı görünmeyen ama kasaya değen kişi ayakta sayılır."""
    return [zones.at_counter(areas, b) and zones.legs_hidden(k) for b, k in zip(boxes, kpts)]


class Scene:
    """Personel, masa ve masa doluluğu kararları; çizim ve çıktı satırları."""

    def __init__(self, areas, fps):
        self.areas = areas
        self.min_frames = max(1, round(config.MIN_TRACK_SEC * fps))
        leave_frames = max(1, round(config.TABLE_LEAVE_SEC * fps))
        self.tables = defaultdict(lambda: zones.TableState(leave_frames))
        self.occupancy = zones.TableOccupancy(areas.get("table", {}), max(1, round(config.TABLE_EMPTY_SEC * fps)))
        self.seen, self.in_staff = Counter(), Counter()
        self.staff, self.last = set(), {}

    def remap(self, merges, expired):
        def root(tid):
            visited = set()
            while tid in merges and tid not in visited:
                visited.add(tid)
                tid = merges[tid]
            return tid

        resolved = {old: root(new) for old, new in merges.items()}
        for old, new in resolved.items():
            if old == new:
                continue
            self.seen[new] += self.seen[old]
            self.in_staff[new] += self.in_staff[old]
            if old in self.staff:
                self.staff.add(new)
            if old in self.tables and (new not in self.tables or self.tables[old].table is not None):
                self.tables[new] = self.tables[old]
        drop = {old for old, new in resolved.items() if old != new} | set(expired)
        for tid in drop:
            self.staff.discard(tid)
            for states in (self.seen, self.in_staff, self.tables, self.last):
                states.pop(tid, None)

    def update(self, idx, boxes, ids, scores, kpts, decisions, merges, expired, tracks, debug, source):
        self.remap(merges, expired)
        people = []
        for box, tid, score, kp, decision in zip(boxes, ids, scores, kpts, decisions):
            raw, confidence, override, posture = decision
            self.seen[tid] += 1
            self.in_staff[tid] += zones.is_staff(self.areas, box)
            was_staff = tid in self.staff
            if (self.in_staff[tid] >= config.STAFF_MIN_FRAMES
                    and self.in_staff[tid] >= self.seen[tid] * config.STAFF_MIN_RATIO):
                self.staff.add(tid)
            else:
                self.staff.discard(tid)
            recheck = tid in merges.values() or idx - self.last.get(tid, idx) > 1 or was_staff != (tid in self.staff)
            self.last[tid] = idx
            table = None if tid in self.staff else self.tables[tid](self.areas, box, kp, posture, recheck)
            state = "Personel" if tid in self.staff else ("At table" if table else posture)
            if debug:
                distance = zones.table_dist(self.areas["table"][table], zones.center(box)) if table else ""
                debug.writerow([idx, tid, raw, confidence, int(override), posture, state, table or "", distance, *source])
            if self.seen[tid] >= self.min_frames:
                people.append((box, tid, state, kp, table))
                if tracks is None:
                    continue
                tracks.writerow([idx, tid, *(round(float(v), 1) for v in box), round(float(score), 3),
                                 posture, state, table or "", *source])
        return people, self.occupancy([table for *_, table in people if table])


def run(pipeline, make_step):
    args = parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    with open_source(args) as (name, count, fps, frames):
        start = time.perf_counter()
        first = next(frames, None)
        if first is None:
            raise ValueError(f"Kaynakta okunabilir kare yok: {name}")
        height, width = first[2].shape[:2]
        size = (width, height)
        zone_path = args.zones
        if zone_path is None and not args.video:
            candidate = config.zones_path(args.seq, args.cam)
            zone_path = candidate if candidate.exists() else None
        areas = zones.load(zone_path, size)
        step = make_step(device, fps, areas, args.imgsz)
        scene = Scene(areas, fps)
        target = config.OUT_DIR / pipeline / (name if args.imgsz == config.IMGSZ else f"{name}_{args.imgsz}")
        folder = staging_directory(target)
        metadata = dict(pipeline=pipeline, source=str(args.video or name), status="running", frames=0,
                        fps=fps, image_size=size, device=str(device), imgsz=args.imgsz,
                        zones=str(zone_path) if zone_path else None, debug_decisions=args.debug_decisions,
                        models=[str(p) for p in (config.POSE_MODEL, config.REID_MODEL, config.POSTURE_LSTM_MODEL)],
                        tracker=yaml.safe_load(config.DEEPOCSORT.read_text(encoding="utf-8")),
                        settings={k: v for k, v in vars(config).items() if k.isupper() and isinstance(v, (int, float))})
        write_metadata(folder, metadata)
        inference = 0.0
        try:
            with ExitStack() as stack:
                if args.show:
                    stack.callback(cv2.destroyAllWindows)
                writer = cv2.VideoWriter(str(folder / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise ValueError(f"Video yazıcısı açılamadı: {folder}")
                source_cols = ["source_frame", "source_time_sec"]
                tracks = open_csv(stack, folder, "tracks.csv",
                                  ["frame", "id", "x1", "y1", "x2", "y2", "score", "posture", "state", "table", *source_cols])
                tables = open_csv(stack, folder, "tables.csv", ["frame", "table", "occupied", "seated", *source_cols])
                debug = None
                if args.debug_decisions:
                    debug = open_csv(stack, folder, "decisions.csv",
                                     ["frame", "id", "raw", "confidence", "counter_override", "posture", "state",
                                      "table", "distance_px", *source_cols])
                status = "complete"
                for idx, (source_frame, timestamp, frame) in enumerate(itertools.chain([first], frames), 1):
                    if frame.shape[:2] != (height, width):
                        raise ValueError(f"Görüntü boyutu değişti: {name}, kare {source_frame}")
                    source = (source_frame, round(timestamp, 6))
                    before = time.perf_counter()
                    result = step(idx, frame)
                    elapsed = time.perf_counter() - before
                    inference += elapsed
                    people, occupancy = scene.update(idx, *result, tracks, debug, source)
                    for table, (full, seated) in occupancy.items():
                        tables.writerow([idx, table, int(full), seated, *source])
                    zones.draw(frame, areas, occupancy)
                    for person in people:
                        draw_person(frame, *person)
                    draw_info(frame, idx, count, 1 / max(elapsed, 1e-6))
                    writer.write(frame)
                    metadata["frames"] = idx
                    if args.show:
                        cv2.imshow(name, cv2.resize(frame, (max(1, width // 2), max(1, height // 2))))
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            status = "partial"
                            break
        except BaseException as exc:
            metadata.update(status="failed", error=str(exc))
            write_metadata(folder, metadata)
            raise
        n = metadata["frames"]
        metadata.update(status=status, inference_fps=n / max(inference, 1e-6), end_to_end_fps=n / (time.perf_counter() - start))
        write_metadata(folder, metadata)
        output = publish(folder, target, status)
        print(f"{n} kare, çıkarım {metadata['inference_fps']:.1f} FPS, uçtan uca {metadata['end_to_end_fps']:.1f} FPS")
        print(f"Çıktı: {output}")
