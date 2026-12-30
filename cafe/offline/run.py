"""Çok kameralı takip: poz, ReID, yerel takip, duruş ve kameralar arası ortak kimlik; video, tracks.csv ve
istatistikler.

    python -m cafe.offline.run --seq E_k01 --cams 15 16
"""
import argparse
from collections import deque
from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from cafe import config
from cafe.core.multicam import tracklet_ids
from cafe.core.multicam.camera_model import load_sequence_rig, table_conflicts, table_plan_centres
from cafe.core.multicam.output import complete, finalize, frame_writer
from cafe.core.multicam.world_tracking import SETTINGS, WorldTracker, observe
from cafe.core.tracking import zones
from cafe.core.tracking.common import Scene, detect_many
from cafe.core.tracking.reid import ReID
from cafe.core.tracking.runtime_io import staging_directory, write_metadata
from cafe.core.tracking.step import make_step
from cafe.core.video import open_frames, prefetch, source_times


def run(args):
    """args.online: write each frame args.lag frames late as it is processed (live)."""
    cams = args.cams
    online = getattr(args, "online", False)
    target = config.OUT_DIR / "multicam" / "_".join([args.seq, *(f"cam{c:02d}" for c in cams),
                                                     *([args.tag] if args.tag else [])])
    cameras = args.cameras or config.seq_config(args.seq, "cameras")
    with ExitStack() as stack:
        videos = dict(zip(cams, args.videos)) if args.videos else {}
        frames = open_frames(stack, args.seq, cams, videos)
        first = next(frames)
        sizes = {c: list(im.shape[1::-1]) for c, im in zip(cams, first[1])}
        rig = load_sequence_rig(cameras, args.tables or config.seq_config(args.seq, "tables"),
                                args.seq, cams, sizes)
        areas = {}
        for c in cams:
            zone_path = config.zones_path(args.seq, c)
            areas[c] = zones.load(zone_path if zone_path.is_file() else None, sizes[c])
            if rig.tables[c].keys() - areas[c].get("table", {}).keys():
                raise ValueError(f"cam{c} için bilinmeyen masa numarası")
        conflicts = table_conflicts({c: table_plan_centres(areas[c].get("table", {}), rig.cameras[c]) for c in cams},
                                    rig.tables)
        for s, ca, ta, cb, tb, d in conflicts:
            print(f"UYARI: ortak masa {s}: cam{ca} masa {ta} ile cam{cb} masa {tb} zeminde {d} m ayrık; tables.json "
                  f"yanlış olabilir (tools dalı: python -m cafe.tools.match_tables --seq {args.seq} --geometry)")
        device = 0 if torch.cuda.is_available() else "cpu"
        models = YOLO(str(config.POSE_MODEL)), ReID(device, args.reid)
        xcam_path = getattr(args, "xcam_reid", None) or (config.XCAM_REID_MODEL if config.XCAM_REID_MODEL.is_file() else None)
        if xcam_path and Path(xcam_path).resolve() == Path(args.reid or config.REID_MODEL).resolve():
            xcam_path = None
        xreid = ReID(device, xcam_path) if xcam_path else None
        steps = {c: make_step(device, config.FPS, areas[c], config.IMGSZ, with_embeddings=True, models=models)
                 for c in cams}
        scenes = {c: Scene(areas[c], config.FPS) for c in cams}
        matcher = WorldTracker(cams, rig.projections, config.FPS)
        pair_model = getattr(args, "pair_model", "llr")
        model = (None if online or getattr(args, "legacy_ids", False)
                 else tracklet_ids.load_model("llr" if pair_model == "llr" else tracklet_ids.MODEL_PATH))
        cluster_cfg = tracklet_ids.ClusterConfig.from_globals() if model else None
        evidence = None if online else tracklet_ids.Evidence(cams, rig.projections, sizes, lens=rig.lens)
        times = None if videos else source_times(args.seq)
        folder = staging_directory(target)
        details = dict(sequence=args.seq, cameras=cams, calibration=str(cameras), reid=str(args.reid or config.REID_MODEL),
                       xcam_reid=str(xcam_path) if xcam_path else None,
                       id_mode="online" if online else "offline", output_lag_frames=args.lag if online else None,
                       id_method="online" if online else "tracklet" if model else "legacy",
                       pair_model=pair_model if model else None,
                       cluster_config=cluster_cfg.to_dict() if cluster_cfg else None,
                       settings=SETTINGS, frames=0, fps=config.FPS, table_conflicts=conflicts,
                       videos={c: str(v) for c, v in videos.items()},
                       device="cuda" if device == 0 else "cpu", status="running")
        write_metadata(folder, details)
        shown_ids, counts = set(), {"rows": 0}
        try:
            with ExitStack() as outputs:
                write_frame = (frame_writer(outputs, folder, cams, sizes, times, set(), details, shown_ids, counts)
                               if online else None)

                def emit(item):
                    """Online: one buffered frame."""
                    idx, images, entries = item
                    fixes = {(r["camera"], r["local_id"], r["old"]): r["new"] for r in matcher.relabels
                             if r["since"] <= idx < r["frame"]}
                    write_frame(idx, images, {c: [(e[0], matcher.resolve(fixes.get((c, e[0], e[1]), e[1])), *e[2:])
                                                  for e in entries[c]] for c in cams})

                buffer, records, occupancies, seated = deque(), [], {}, {}
                keypoints = []
                cut_detector, scene_cuts = tracklet_ids.CutDetector(), []
                def infer(item):
                    """Tüm kameraların pose ve ReID'si tek toplu geçişte: {kamera: (tespitler, ReID vektörleri)}."""
                    images = item[1]
                    found = detect_many(models[0], images, config.IMGSZ, device, [areas[c] for c in cams])
                    embs = models[1].many(images, [d for d, _ in found])
                    return {c: (f, e) for c, f, e in zip(cams, found, embs)}

                source = (prefetch(chain([first], frames), infer) if config.BATCH_CAMERAS
                          else ((item, {}) for item in chain([first], frames)))
                for (idx, images), batch in source:
                    if cut_detector.update(images):
                        scene_cuts.append(idx)
                    groups, entries = {}, {}
                    for c, frame in zip(cams, images):
                        if list(frame.shape[1::-1]) != sizes[c]:
                            raise ValueError(f"cam{c}, kare {idx}: görüntü boyutu değişti")
                        result, embeddings = steps[c](idx, frame, *batch.get(c, (None, None)))
                        boxes, ids, _, kpts, decisions, merges, expired = result
                        if xreid is not None:
                            embeddings = xreid(frame, np.asarray(boxes, float).reshape(-1, 4))
                        matcher.remap(c, merges, expired)
                        people, occupancy = scenes[c].update(idx, *result, None, None, (idx, (idx - 1) / config.FPS))
                        if online:
                            zones.draw(frame, areas[c], occupancy)
                        else:
                            occupancies[(idx, c)] = occupancy
                            seated[(idx, c)] = [(tid, table) for _, tid, _, _, table in people if table]
                        obs, tables = [], []
                        for box, tid, kp, d, emb in zip(boxes, ids, kpts, decisions, embeddings):
                            table = None if tid in scenes[c].staff else scenes[c].tables[tid].table
                            cut = tracklet_ids.at_border(box, sizes[c])
                            keypoints.append((idx, c, tid, np.asarray(kp, np.float32)))
                            box, kp = rig.cameras[c].undistort_view(box, kp)
                            obs.append(observe(tid, box, kp, d[-1], rig.tables[c].get(table), emb, cut))
                            tables.append(table)
                        groups[c] = obs
                        entries[c] = [(o.local_id, table, o.shared_table, o.posture, zones.zone_of(areas[c], box), box)
                                      for o, table, box in zip(obs, tables, boxes)]
                    queue = {c: {local for local, table, _, posture, zone, _ in entries[c]
                                 if zone == "queue" and posture == "Standing" and table is None} for c in cams}
                    assignments = matcher.update(groups, times[idx - 1] if times else None, queue)
                    if evidence is not None:
                        evidence.add(idx, groups, queue)
                    entries = {c: [(e[0], gid, *e[1:]) for e, gid in zip(entries[c], assignments[c])] for c in cams}
                    if online:
                        buffer.append((idx, images, entries))
                        if len(buffer) > args.lag:
                            emit(buffer.popleft())
                    else:
                        records += [(idx, c, *e) for c in cams for e in entries[c]]
                while buffer:
                    emit(buffer.popleft())
            if not online:
                finalize(folder, args.seq, cams, videos, idx, records, keypoints, evidence, matcher, scene_cuts,
                         occupancies, seated, times, rig, areas, sizes, details, model, cluster_cfg, shown_ids, counts)
        except BaseException as exc:
            details.update(status="failed", error=str(exc))
            write_metadata(folder, details)
            raise
        complete(folder, target, details, shown_ids, counts, matcher, scene_cuts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seq", default="E_s01")
    parser.add_argument("--cams", type=int, nargs="+", default=[15, 16])
    parser.add_argument("--cameras", type=Path, help="kamera modelleri (varsayılan scenes/<mekân>/<seq>/cameras.json)")
    parser.add_argument("--tables", type=Path, help="ortak masa eşlemesi (varsayılan scenes/<mekân>/<seq>/tables.json)")
    parser.add_argument("--videos", type=Path, nargs="+",
                        help="kamera başına video dosyası (--cams sırasıyla); verilmezse veri setinin kareleri okunur")
    parser.add_argument("--tag", help="çıktı klasörü adına eklenir")
    parser.add_argument("--lag", type=int, default=25,
                        help="--online: çıktı bu kadar kare geç yazılır; bu sürede birleşen kimlikler baştan son "
                             "hâliyle çizilir")
    parser.add_argument("--online", action="store_true",
                        help="kareleri işlendikçe yaz (canlı); varsayılan: kimlikleri kesit sonunda düzelt, sonra yaz")
    parser.add_argument("--reid", type=Path, help="OSNet ağırlıkları (varsayılan config.REID_MODEL)")
    parser.add_argument("--xcam-reid", type=Path,
                        help="yalnız kameralar arası eşlemede kullanılan OSNet ağırlıkları (varsayılan "
                             "config.XCAM_REID_MODEL; yerel takip --reid ile kalır)")
    parser.add_argument("--pair-model", choices=["llr", "logistic"], default="llr",
                        help="kameralar arası kenar ağırlıkları: llr (etiketsiz, kesitin kendisinden; varsayılan) ya da "
                             "logistic (GT ile öğrenilmiş cafe/core/multicam/pair_model.json, karşılaştırma için)")
    parser.add_argument("--legacy-ids", action="store_true",
                        help="çevrimdışı kipte yerel iz kümelemesi yerine eski kimlik düzeltmesini (offline_ids) kullan")
    args = parser.parse_args()
    if len(set(args.cams)) != len(args.cams) or not 2 <= len(args.cams) <= 4:
        parser.error("2-4 farklı kamera gerekli")
    if args.videos and len(args.videos) != len(args.cams):
        parser.error("--videos, --cams ile aynı sayıda olmalı")
    run(args)


if __name__ == "__main__":
    main()
