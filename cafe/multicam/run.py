"""Çok kameralı takip: kamera başına poz, ReID, yerel takip ve duruş; kameralar arası ortak kimlik (WorldTracker);
video (paired.mp4 / grid.mp4), tracks.csv, run.json ve masa / kuyruk istatistikleri (stats/).

    python -m cafe.multicam.run --seq E_k01 --cams 15 16
"""
import argparse
import colorsys
import csv
from collections import Counter, deque
from contextlib import ExitStack
from itertools import chain, zip_longest
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from cafe import config
from cafe.multicam import table_stats
from cafe.tracking import zones
from cafe.tracking.common import Scene
from cafe.tracking.draw import draw_label
from cafe.multicam.lens import undistort_points
from cafe.tracking.reid import ReID
from cafe.multicam.rig import rig_from_cameras
from cafe.tracking.run import make_step
from cafe.tracking.runtime_io import open_csv, open_source, publish, staging_directory, write_metadata
from cafe.multicam.world_tracking import SETTINGS, WorldTracker, observe


def align_frames(sources, cams=(1, 2), strict=True):
    """strict=False (separate video files): stop at the shortest source instead of failing."""
    for idx, pair in enumerate(zip_longest(*sources), 1):
        if not strict and any(item is None for item in pair):
            return
        for cam, item in zip(cams, pair):
            if item is None or item[0] != idx:
                raise ValueError(f"cam{cam:02d}: senkron kare eksik: {idx}")
        yield idx, [item[2] for item in pair]


def source_times(seq, source_fps=29.97):
    """Seconds of each sequence frame from clip_map.csv: frames of one clip are orig_frame apart in the source video,
    consecutive clips are taken as back to back. None without a clip map."""
    path = config.DATA_DIR / seq / "clip_map.csv"
    if not path.is_file():
        return None
    times, previous = [], None
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if previous is None:
                times.append(0.0)
            elif row["clip"] == previous["clip"]:
                times.append(times[-1] + (int(row["orig_frame"]) - int(previous["orig_frame"])) / source_fps)
            else:
                times.append(times[-1] + 1 / config.FPS)
            previous = row
    return times


def renumber(frames):
    """Video sources number frames in source time; the pipeline counts processed frames from 1."""
    return ((i, t, image) for i, (_, t, image) in enumerate(frames, 1))


def compose_panes(panes):
    """Two panes side by side; three or four in a 2x2 grid with black filling the empty cell."""
    if len(panes) == 2:
        return np.hstack(panes)
    cells = list(panes) + [np.zeros_like(panes[0])] * (4 - len(panes))
    return np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])


def draw_id(frame, box, cam, local, gid):
    rgb = colorsys.hsv_to_rgb((gid * .618034) % 1, .85, .85)
    color = tuple(round(c * 255) for c in reversed(rgb))
    x, y, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x, y), (x2, y2), color, 3)
    draw_label(frame, f"G{gid}", x, y, color)
    cv2.putText(frame, f"cam{cam}:{local}", (x + 2, max(15, y + 17)), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (255, 255, 255), 2, cv2.LINE_AA)


def undistort_view(box, kp, k, size):
    """Box and keypoints in lens-corrected pixels, like the camera models."""
    kp = kp.copy()
    kp[:, :2] = undistort_points(kp[:, :2], k, size)
    corners = undistort_points(np.float64([[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]]),
                               k, size)
    return np.array([*corners.min(0), *corners.max(0)]), kp


def zone_of(area, box):
    """'queue' when the feet (box bottom centre) are in a drawn queue zone; without one, 'counter' in front of the
    counter."""
    if area.get("queue"):
        inside = any(zones.contains(q, ((box[0] + box[2]) / 2, box[3])) for q in area["queue"])
        return "queue" if inside else ""
    return "counter" if zones.at_counter(area, box) and not zones.behind_counter(area, box) else ""


def run(args):
    cams = args.cams
    target = config.OUT_DIR / "multicam" / "_".join([args.seq, *(f"cam{c:02d}" for c in cams),
                                                     *([args.tag] if args.tag else [])])
    cameras = args.cameras or config.seq_config(args.seq, "cameras")
    with ExitStack() as stack:
        videos = dict(zip(cams, args.videos)) if args.videos else {}
        sources = [stack.enter_context(open_source(argparse.Namespace(video=str(videos[c]) if videos else None,
                                                                       seq=args.seq, cam=c))) for c in cams]
        streams = [renumber(s[3]) for s in sources] if videos else [s[3] for s in sources]
        frames = align_frames(streams, cams, strict=not videos)
        first = next(frames)
        sizes = {c: list(im.shape[1::-1]) for c, im in zip(cams, first[1])}
        rig = rig_from_cameras(cameras, args.tables or config.seq_config(args.seq, "tables"),
                               args.seq, cams, sizes)
        areas = {}
        for c in cams:
            zone_path = config.zones_path(args.seq, c)
            areas[c] = zones.load(zone_path if zone_path.is_file() else None, sizes[c])
            if rig.tables[c].keys() - areas[c].get("table", {}).keys():
                raise ValueError(f"cam{c} için bilinmeyen masa numarası")
        device = 0 if torch.cuda.is_available() else "cpu"
        models = YOLO(str(config.POSE_MODEL)), ReID(device, args.reid)
        steps = {c: make_step(device, config.FPS, areas[c], config.IMGSZ, with_embeddings=True, models=models)
                 for c in cams}
        scenes = {c: Scene(areas[c], config.FPS) for c in cams}
        matcher = WorldTracker(cams, rig.projections, config.FPS)
        times = None if videos else source_times(args.seq)
        folder = staging_directory(target)
        details = dict(sequence=args.seq, cameras=cams, calibration=str(cameras), reid=str(args.reid or config.REID_MODEL),
                       output_lag_frames=args.lag, settings=SETTINGS, frames=0, fps=config.FPS,
                       videos={c: str(v) for c, v in videos.items()},
                       device="cuda" if device == 0 else "cpu", status="running")
        write_metadata(folder, details)
        shown_ids, counts = set(), {"rows": 0}
        try:
            with ExitStack() as outputs:
                height = min(540, *(size[1] for size in sizes.values()))
                width, source_height = sizes[cams[0]]
                pane_size = (2 * round(width * height / source_height / 2), height)
                canvas = compose_panes([np.zeros((height, pane_size[0], 3), np.uint8)] * len(cams))
                video = "paired.mp4" if len(cams) == 2 else "grid.mp4"
                writer = cv2.VideoWriter(str(folder / video), cv2.VideoWriter_fourcc(*"mp4v"),
                                         config.FPS, (canvas.shape[1], canvas.shape[0]))
                outputs.callback(writer.release)
                if not writer.isOpened():
                    raise ValueError("Çok kameralı video yazıcısı açılamadı")
                rows = open_csv(outputs, folder, "tracks.csv",
                                ["frame", "time_sec", "camera", "local_id", "global_id", "local_table",
                                 "shared_table", "status", "posture", "zone", "x1", "y1", "x2", "y2"])
                buffer, written = deque(), [0]

                def emit(item):
                    """Draw and write one buffered frame. IDs merged since then are drawn as their survivor; queue
                    corrections are drawn from the moment the person left the queue."""
                    idx, images, groups, local_tables, raw_boxes, places, assignments = item
                    seconds = times[idx - 1] if times else (idx - 1) / config.FPS
                    fixes = {(r["camera"], r["local_id"], r["old"]): r["new"] for r in matcher.relabels
                             if r["since"] <= idx < r["frame"]}
                    ids = {c: [matcher.resolve(fixes.get((c, o.local_id, g), g)) for o, g in zip(groups[c],
                                                                                                assignments[c])]
                           for c in cams}
                    spread = Counter(g for c in cams for g in set(ids[c]))
                    panes = []
                    for c, frame in zip(cams, images):
                        for o, gid, table, raw, zone in zip(groups[c], ids[c], local_tables[c], raw_boxes[c],
                                                            places[c]):
                            counts["rows"] += 1
                            rows.writerow([idx, round(seconds, 3), c, o.local_id, gid, table or "",
                                           o.shared_table or "", "confirmed" if spread[gid] > 1 else "single",
                                           o.posture, zone, *(round(float(v), 1) for v in raw)])
                            draw_id(frame, raw, c, o.local_id, gid)
                            shown_ids.add(gid)
                        pane = cv2.resize(frame, pane_size)
                        draw_label(pane, f"cam{c}  frame {idx}", 6, 24, (50, 50, 50))
                        panes.append(pane)
                    # Unevenly spaced source frames are repeated so that the video plays in source time.
                    repeat = max(1, round(times[idx] * config.FPS) - written[0]) if times and idx < len(times) else 1
                    for _ in range(repeat):
                        writer.write(compose_panes(panes))
                    written[0] += repeat
                    details["frames"] = idx

                for idx, images in chain([first], frames):
                    groups, local_tables, raw_boxes, places = {}, {}, {}, {}
                    for c, frame in zip(cams, images):
                        if list(frame.shape[1::-1]) != sizes[c]:
                            raise ValueError(f"cam{c}, kare {idx}: görüntü boyutu değişti")
                        result, embeddings = steps[c](idx, frame)
                        boxes, ids, _, kpts, decisions, merges, expired = result
                        matcher.remap(c, merges, expired)
                        _, occupancy = scenes[c].update(idx, *result, None, None, (idx, (idx - 1) / config.FPS))
                        zones.draw(frame, areas[c], occupancy)
                        obs, tables = [], []
                        for box, tid, kp, d, emb in zip(boxes, ids, kpts, decisions, embeddings):
                            table = None if tid in scenes[c].staff else scenes[c].tables[tid].table
                            box, kp = undistort_view(box, kp, rig.lens[c], sizes[c])
                            obs.append(observe(tid, box, kp, d[-1], rig.tables[c].get(table), emb))
                            tables.append(table)
                        groups[c], local_tables[c], raw_boxes[c] = obs, tables, boxes
                        places[c] = [zone_of(areas[c], box) for box in boxes]
                    queue = {c: {o.local_id for o, table, zone in zip(groups[c], local_tables[c], places[c])
                                 if zone == "queue" and o.posture == "Standing" and table is None} for c in cams}
                    assignments = matcher.update(groups, times[idx - 1] if times else None, queue)
                    buffer.append((idx, images, groups, local_tables, raw_boxes, places, assignments))
                    if len(buffer) > args.lag:
                        emit(buffer.popleft())
                while buffer:
                    emit(buffer.popleft())
        except BaseException as exc:
            details.update(status="failed", error=str(exc))
            write_metadata(folder, details)
            raise
        details.update(status="complete", global_ids=len(shown_ids), observations=counts["rows"],
                       link_breaks=matcher.breaks, merges=matcher.merges)
        try:
            table_stats.compute(folder, name=target.name)
        except Exception as exc:  # the tracking output is published anyway
            details["stats_error"] = str(exc)
            print("istatistik üretilemedi:", exc)
        write_metadata(folder, details)
        print(publish(folder, target, "complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seq", default="E_s01")
    parser.add_argument("--cams", type=int, nargs="+", default=[15, 16])
    parser.add_argument("--cameras", type=Path, help="kamera modelleri (varsayılan scenes/<mekân>/<seq>/cameras.json)")
    parser.add_argument("--tables", type=Path, help="ortak masa eşlemesi (varsayılan scenes/<mekân>/<seq>/tables.json)")
    parser.add_argument("--videos", type=Path, nargs="+",
                        help="kamera başına video dosyası (--cams sırasıyla); verilmezse veri setinin kareleri okunur")
    parser.add_argument("--tag", help="çıktı klasörü adına eklenir")
    parser.add_argument("--lag", type=int, default=25,
                        help="çıktı bu kadar kare geç yazılır; bu sürede birleşen kimlikler baştan son hâliyle çizilir")
    parser.add_argument("--reid", type=Path, help="OSNet ağırlıkları (varsayılan config.REID_MODEL)")
    args = parser.parse_args()
    if len(set(args.cams)) != len(args.cams) or not 2 <= len(args.cams) <= 4:
        parser.error("2-4 farklı kamera gerekli")
    if args.videos and len(args.videos) != len(args.cams):
        parser.error("--videos, --cams ile aynı sayıda olmalı")
    run(args)
