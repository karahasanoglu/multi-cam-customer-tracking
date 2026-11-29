import argparse
import colorsys
from contextlib import ExitStack
from itertools import chain, zip_longest
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import config
import zones
from common import Scene
from draw import draw_label
from global_tracking import MultiCamTracker, SETTINGS, observe
from reid import ReID
from lens import undistort_points
from rig import rig_from_cameras, rig_from_pair
from run_pose_tracking_lstm import make_step
from runtime_io import open_csv, open_source, publish, staging_directory, write_metadata


def align_frames(sources, cams=(1, 2), strict=True):
    """strict=False (separate video files): stop at the shortest source instead of failing."""
    for idx, pair in enumerate(zip_longest(*sources), 1):
        if not strict and any(item is None for item in pair):
            return
        for cam, item in zip(cams, pair):
            if item is None or item[0] != idx:
                raise ValueError(f"cam{cam:02d}: senkron kare eksik: {idx}")
        yield idx, [item[2] for item in pair]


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
    color = (110, 110, 110)
    if gid is not None:
        rgb = colorsys.hsv_to_rgb((gid * .618034) % 1, .85, .85)
        color = tuple(round(c * 255) for c in reversed(rgb))
    x, y, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x, y), (x2, y2), color, 3)
    if gid is not None:
        draw_label(frame, f"G{gid}", x, y, color)
    cv2.putText(frame, f"cam{cam}:{local}", (x + 2, max(15, y + 17)), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (255, 255, 255), 2, cv2.LINE_AA)


def run(args):
    cams = args.cams
    target = config.OUT_DIR / "multicam" / "_".join([args.seq, *(f"cam{c:02d}" for c in cams), *([args.tag] if args.tag else [])])
    with ExitStack() as stack:
        videos = dict(zip(cams, args.videos)) if args.videos else {}
        sources = [stack.enter_context(open_source(argparse.Namespace(video=str(videos[c]) if videos else None,
                                                                       seq=args.seq, cam=c))) for c in cams]
        streams = [renumber(s[3]) for s in sources] if videos else [s[3] for s in sources]
        frames = align_frames(streams, cams, strict=not videos)
        first = next(frames)
        sizes = {c: list(im.shape[1::-1]) for c, im in zip(cams, first[1])}
        if args.cameras:
            rig = rig_from_cameras(args.cameras, args.tables or config.ROOT / "configs" / f"{args.seq}_tables.json",
                                   args.seq, cams, sizes)
        else:
            rig = rig_from_pair(args.calibration, args.epipolar, args.seq, cams, sizes)
        areas = {}
        for c in cams:
            zone_path = config.DATA_DIR / args.seq / f"cam{c:02d}" / "zones.json"
            areas[c] = zones.load(zone_path if zone_path.is_file() else None, sizes[c])
            if rig.tables[c].keys() - areas[c].get("table", {}).keys():
                raise ValueError(f"cam{c} için bilinmeyen masa numarası")
        device = 0 if torch.cuda.is_available() else "cpu"
        models = YOLO(str(config.POSE_MODEL)), ReID(device)
        steps = {c: make_step(device, config.FPS, areas[c], config.IMGSZ, with_embeddings=True, models=models)
                 for c in cams}
        scenes = {c: Scene(areas[c], config.FPS) for c in cams}
        matcher = MultiCamTracker(cams, rig.pairs)
        folder = staging_directory(target)
        details = dict(sequence=args.seq, cameras=cams, calibration=str(args.cameras or args.calibration),
                       reference=rig.reference, to_reference={c: m.tolist() for c, m in rig.to_reference.items()},
                       pairs=[dict(cameras=list(p), fundamental=g.fundamental is not None,
                                   seated=g.seated_matrix is not None) for p, g in rig.pairs.items()],
                       settings=SETTINGS, frames=0, fps=config.FPS,
                       videos={c: str(v) for c, v in videos.items()},
                       device="cuda" if device == 0 else "cpu", status="running")
        write_metadata(folder, details)
        shown_ids, counts = set(), {"rows": 0, "with_gid": 0}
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
                                ["frame", "camera", "local_id", "global_id", "local_table", "shared_table",
                                 "status", "x1", "y1", "x2", "y2"])
                for idx, images in chain([first], frames):
                    groups, local_tables, raw_boxes = {}, {}, {}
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
                            if c in rig.lens:
                                # Model-based rig: keypoints and box in lens-corrected pixels, like its geometry.
                                k, size = rig.lens[c], sizes[c]
                                kp = kp.copy()
                                kp[:, :2] = undistort_points(kp[:, :2], k, size)
                                corners = undistort_points(np.float64([[box[0], box[1]], [box[2], box[1]],
                                                                       [box[0], box[3]], [box[2], box[3]]]), k, size)
                                box = np.array([*corners.min(0), *corners.max(0)])
                            # Points stay in the camera's own pixels; the tracker transfers them per pair.
                            obs.append(observe(tid, box, kp, d[-1], rig.tables[c].get(table), emb,
                                               rig.hulls[c], np.eye(3)))
                            tables.append(table)
                        groups[c], local_tables[c], raw_boxes[c] = obs, tables, boxes
                    assignments = matcher.update(groups)
                    provisional = {k[:2] for k in matcher.pending} | {k[2:] for k in matcher.pending}
                    panes = []
                    for c, frame in zip(cams, images):
                        for o, gid, table, raw in zip(groups[c], assignments[c], local_tables[c], raw_boxes[c]):
                            status = "confirmed" if gid else ("pending" if (c, o.local_id) in provisional else "local")
                            counts["rows"] += 1
                            counts["with_gid"] += bool(gid)
                            rows.writerow([idx, c, o.local_id, gid or "", table or "", o.shared_table or "",
                                           status, *(round(float(v), 1) for v in raw)])
                            draw_id(frame, raw, c, o.local_id, gid)
                            if gid:
                                shown_ids.add(gid)
                        pane = cv2.resize(frame, pane_size)
                        draw_label(pane, f"cam{c}  frame {idx}", 6, 24, (50, 50, 50))
                        panes.append(pane)
                    writer.write(compose_panes(panes))
                    details["frames"] = idx
        except BaseException as exc:
            details.update(status="failed", error=str(exc))
            write_metadata(folder, details)
            raise
        details.update(status="complete", confirmed_ids=len(shown_ids), observations=counts["rows"],
                       link_breaks=matcher.breaks,
                       share_with_gid=round(counts["with_gid"] / max(counts["rows"], 1), 3))
        write_metadata(folder, details)
        print(publish(folder, target, "complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="E_s01")
    parser.add_argument("--cams", type=int, nargs="+", default=[15, 16])
    parser.add_argument("--calibration", type=Path, help="İki kameralı zemin kalibrasyonu")
    parser.add_argument("--cameras", type=Path,
                        help="Kamera modelleri (tools/bundle_calib.py: configs/<seq>_cameras.json); 2-4 kamera")
    parser.add_argument("--tables", type=Path, help="ortak masa eşlemesi (varsayılan configs/<seq>_tables.json)")
    parser.add_argument("--videos", type=Path, nargs="+",
                        help="kamera başına video dosyası (--cams sırasıyla); verilmezse veri setinin kareleri okunur")
    parser.add_argument("--tag", help="çıktı klasörü adına eklenir (aynı kameralarla farklı kalibrasyonları ayırmak için)")
    parser.add_argument("--epipolar", type=Path,
                        help="Üst gövde kalibrasyonu (varsayılan: zemin dosyasının yanında <ad>_epipolar.json)")
    args = parser.parse_args()
    if len(set(args.cams)) != len(args.cams) or not 2 <= len(args.cams) <= 4:
        parser.error("2-4 farklı kamera gerekli")
    if args.videos and len(args.videos) != len(args.cams):
        parser.error("--videos, --cams ile aynı sayıda olmalı")
    if not args.cameras and (not args.calibration or len(args.cams) != 2):
        parser.error("--cameras ya da iki kamera için --calibration gerekli")
    run(args)
