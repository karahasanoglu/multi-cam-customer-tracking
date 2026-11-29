"""Dört (veya daha az) senkron kamerada görünüşe dayalı ortak kimlik, çevrimdışı.

1. geçiş: her kamerada tek kamera takibi ve OSNet vektörleri; kalibre bir çift varsa (--pair) onun onaylı geometrik
   eşleşmeleri zorunlu bağ olur. Sonuç önbelleğe yazılır (--reuse ile yeniden kullanılır).
2. İzler src/global_ids.py ile kümelenir.
3. 2. geçiş: kareler yeniden okunur, ızgara video ve CSV yazılır."""
import argparse
import csv
import json
import pickle
from contextlib import ExitStack
from dataclasses import replace
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import config
import zones
from common import Scene
from draw import draw_label
from floor_plan import load_plan
from global_ids import Tracklet, cluster_tracklets
from global_tracking import MultiCamTracker, observe
from reid import ReID
from rig import rig_from_pair
from run_multicam import align_frames, compose_panes, draw_id
from run_pose_tracking_lstm import make_step
from runtime_io import open_source, publish, staging_directory, write_metadata

MIN_CROP_H = 80
MAX_IOU = .3


def iou_matrix(boxes):
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    x1 = np.maximum(b[:, None, 0], b[None, :, 0]); y1 = np.maximum(b[:, None, 1], b[None, :, 1])
    x2 = np.minimum(b[:, None, 2], b[None, :, 2]); y2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    m = inter / (area[:, None] + area[None] - inter + 1e-9)
    np.fill_diagonal(m, 0)
    return m


def good_crops(boxes, size):
    """Ortalama vektöre girecek kırpıntılar: yeterince büyük, kenara değmeyen, örtülmeyen."""
    w, h = size
    overlap = iou_matrix(boxes).max(1) if len(boxes) > 1 else np.zeros(len(boxes))
    return [(b[3] - b[1] >= MIN_CROP_H and b[0] > 2 and b[1] > 2 and b[2] < w - 2 and b[3] < h - 2 and o < MAX_IOU)
            for b, o in zip(boxes, overlap)]


def resolve(alias, key):
    while key in alias:
        key = alias[key]
    return key


def frame_ids(entries, cam, alias, gid):
    """Bir kameranın bir karesindeki (yerel kimlik, kutu) kayıtları için global ID'ler. Relinker sonradan bir kimliği
    başkasına bağladıysa ve ikisi bu karede birlikte görünüyorsa, G yalnız kimliği zaten hedef olan ize verilir."""
    keys = [resolve(alias, (cam, lid)) for lid, _ in entries]
    counts = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    return [gid.get(k) if counts[k] == 1 or k == (cam, lid) else None for (lid, _), k in zip(entries, keys)]


def collect(args, cams, sizes_out):
    """1. geçiş. Dönüş: kare kayıtları, iz kayıtları, takma adlar (relinker), zorunlu bağlar."""
    frames_log, tracks, alias, links = [], {}, {}, set()
    with ExitStack() as stack:
        sources = [stack.enter_context(open_source(argparse.Namespace(video=None, seq=args.seq, cam=c))) for c in cams]
        frames = align_frames([s[3] for s in sources], cams)
        first = next(frames)
        sizes = {c: list(im.shape[1::-1]) for c, im in zip(cams, first[1])}
        sizes_out.update(sizes)
        areas = {}
        for c in cams:
            path = config.DATA_DIR / args.seq / f"cam{c:02d}" / "zones.json"
            areas[c] = zones.load(path if path.is_file() else None, sizes[c])
        device = 0 if torch.cuda.is_available() else "cpu"
        models = YOLO(str(config.POSE_MODEL)), ReID(device)
        steps = {c: make_step(device, config.FPS, areas[c], config.IMGSZ, with_embeddings=True, models=models)
                 for c in cams}
        scenes = {c: Scene(areas[c], config.FPS) for c in cams}
        pair = rig = matcher = None
        if args.pair:
            pair = tuple(args.pair)
            rig = rig_from_pair(args.pair_calibration, None, args.seq, list(pair), sizes)
            matcher = MultiCamTracker(list(pair), rig.pairs)
        for idx, images in chain([first], frames):
            log, groups = {}, {}
            for c, frame in zip(cams, images):
                result, embeddings = steps[c](idx, frame)
                boxes, ids, _, kpts, decisions, merges, expired = result
                for old, new in merges.items():
                    alias[(c, old)] = (c, new)
                scenes[c].update(idx, *result, None, None, (idx, (idx - 1) / config.FPS))
                ok = good_crops(boxes, sizes[c])
                log[c] = [(int(t), [round(float(v), 1) for v in b]) for t, b in zip(ids, boxes)]
                for t, b, e, g in zip(ids, boxes, embeddings, ok):
                    rec = tracks.setdefault((c, int(t)), {"frames": [], "good": [], "all": [], "heights": [], "tables": []})
                    rec["frames"].append(idx)
                    rec["heights"].append(float(b[3] - b[1]))
                    rec["tables"].append(None if t in scenes[c].staff or t not in scenes[c].tables
                                         else scenes[c].tables[t].table)
                    rec["all"].append(e)
                    if g:
                        rec["good"].append(e)
                if matcher is not None and c in pair:
                    matcher.remap(c, merges, expired)
                    groups[c] = [observe(t, b, kp, d[-1], rig.tables[c].get(
                        None if t in scenes[c].staff else scenes[c].tables[t].table), e, rig.hulls[c], np.eye(3))
                        for b, t, kp, d, e in zip(boxes, ids, kpts, decisions, embeddings)]
            if matcher is not None:
                gids = matcher.update(groups)
                by_gid = {}
                for c in pair:
                    for o, g in zip(groups[c], gids[c]):
                        if g:
                            by_gid.setdefault(g, []).append((c, int(o.local_id)))
                for members in by_gid.values():
                    links.update((members[0], m) for m in members[1:])
            frames_log.append(log)
    return frames_log, tracks, alias, links


def build_tracklets(tracks, alias, min_frames, min_height=0, table_map=None):
    """İz kayıtlarını Relinker takma adlarıyla birleştirir. Kısa izler ve ortanca kutu yüksekliği min_height'tan küçük
    izler kümelemeye girmez (yerel kimlikle kalır). Yerel masa numaraları ortak masa numaralarına çevrilir."""
    table_map = table_map or {}
    merged = {}
    for key, rec in tracks.items():
        dst = merged.setdefault(resolve(alias, key), {"frames": [], "good": [], "all": [], "heights": [], "tables": []})
        for k in dst:
            dst[k] += rec.get(k, [])
    out = []
    for (cam, lid), rec in merged.items():
        if len(set(rec["frames"])) < min_frames:
            continue
        if rec["heights"] and np.median(rec["heights"]) < min_height:
            continue
        vecs = np.asarray(rec["good"] or rec["all"], dtype=float)
        mean = vecs.mean(0)
        tables = {int(f): table_map.get(cam, {}).get(t) for f, t in zip(rec["frames"], rec["tables"]) if t is not None}
        tables = {f: t for f, t in tables.items() if t is not None}
        out.append(Tracklet(cam, lid, np.unique(rec["frames"]), mean / (np.linalg.norm(mean) + 1e-9), tables))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="E_s01")
    parser.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    parser.add_argument("--pair", type=int, nargs=2, default=[15, 16], help="geometrisi kalibre çift (zorunlu bağ)")
    parser.add_argument("--pair-calibration", type=Path, default=config.ROOT / "configs" / "E_s01_cam15_cam16.json")
    parser.add_argument("--no-pair", action="store_true")
    parser.add_argument("--min-sim", type=float, default=.60,
                        help="E_s01 ölçümü: BoxMOT osnet_ibn vektörleriyle 0,60; Café OSNet ile 0,65")
    parser.add_argument("--min-overlap", type=int, default=3)
    parser.add_argument("--min-height", type=float, default=150, help="bu ortanca kutu yüksekliğinin altındaki izler G almaz")
    parser.add_argument("--tables", type=Path, help="ortak masa eşlemesi (varsayılan configs/<seq>_tables.json)")
    parser.add_argument("--table-conflict", type=int, default=5, help="farklı masada görülme kare sınırı")
    parser.add_argument("--similarity", choices=("mean", "gallery"), default="gallery",
                        help="gallery: --features dosyasındaki en net kırpıntı galerileri (en iyi 3 çift)")
    parser.add_argument("--speed", type=float, default=4.0, help="aynı kamera parçaları için kutu boyu/sn hız sınırı")
    parser.add_argument("--plan", type=Path, help="kamera -> kroki homografileri (varsayılan configs/<seq>_plan.json)")
    parser.add_argument("--max-dist", type=float, default=1.5, help="krokide bu kadar metreden uzak izler birleşmez")
    parser.add_argument("--reuse", action="store_true", help="1. geçiş önbelleğini kullan")
    parser.add_argument("--features", type=Path,
                        help="tools/compare_reid.py çıktısı: iz vektörleri bu dosyadan alınır (örn. BoxMOT osnet_ibn)")
    args = parser.parse_args()
    if args.no_pair:
        args.pair = None
    cams = args.cams
    target = config.OUT_DIR / "global_ids" / args.seq
    cache = config.OUT_DIR / "global_ids" / f"{args.seq}_{'_'.join(map(str, cams))}_cache.pkl"
    sizes = {}
    if args.reuse and cache.exists():
        frames_log, tracks, alias, links, sizes = pickle.load(open(cache, "rb"))
    else:
        frames_log, tracks, alias, links = collect(args, cams, sizes)
        cache.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump((frames_log, tracks, alias, links, sizes), open(cache, "wb"))

    min_frames = max(1, round(config.MIN_TRACK_SEC * config.FPS))
    table_path = args.tables or config.ROOT / "configs" / f"{args.seq}_tables.json"
    table_map = {}
    if table_path.exists():
        raw = json.loads(table_path.read_text(encoding="utf-8"))
        table_map = {int(c): {int(k): int(v) for k, v in m.items()} for c, m in raw.items() if c.isdigit()}
    tracklets = build_tracklets(tracks, alias, min_frames, args.min_height, table_map)
    if args.features:
        data = np.load(args.features)
        external = {tuple(map(int, k)): f for k, f in zip(data["keys"], data["feats"])}
        gallery = {}
        if "gallery" in data:
            gallery = {tuple(map(int, k)): g[:n] for k, g, n in zip(data["keys"], data["gallery"], data["gallery_n"])}
        tracklets = [replace(t, feature=external[(t.cam, t.local_id)], gallery=gallery.get((t.cam, t.local_id)))
                     for t in tracklets if (t.cam, t.local_id) in external]
    boxes = {}
    for idx, log in enumerate(frames_log, 1):
        for c, entries in log.items():
            for lid, box in entries:
                boxes.setdefault(resolve(alias, (c, lid)), {})[idx] = box
    for t in tracklets:
        t.boxes = boxes.get((t.cam, t.local_id), {})
    plan_path = args.plan or config.ROOT / "configs" / f"{args.seq}_plan.json"
    plan = load_plan(plan_path, sizes) if plan_path.exists() else {}
    for t in tracklets:
        if t.cam not in plan:
            continue
        # Ayak noktası yalnız masada oturmayan ve kutusu alt kenara değmeyen karelerde (oturanlarda bacak gizli).
        frames = [f for f, b in sorted(t.boxes.items()) if f not in t.tables and b[3] < sizes[t.cam][1] - 3]
        if frames:
            feet = [((t.boxes[f][0] + t.boxes[f][2]) / 2, t.boxes[f][3]) for f in frames]
            t.positions = {f: tuple(p) for f, p in zip(frames, plan[t.cam].to_plan(feet))}
    must = [(resolve(alias, a), resolve(alias, b)) for a, b in links]
    gid = cluster_tracklets(tracklets, must, args.min_sim, args.min_overlap, args.table_conflict, args.speed,
                            args.similarity, max_dist=args.max_dist if plan else None)
    clusters = {}
    for key, g in gid.items():
        clusters.setdefault(g, []).append(key)
    cross = sum(len({c for c, _ in v}) > 1 for v in clusters.values())
    print(f"iz {len(tracklets)}, zorunlu bağ {len(must)}, küme {len(clusters)}, birden çok kamerada {cross}")

    folder = staging_directory(target)
    details = dict(sequence=args.seq, cameras=cams, pair=args.pair, min_sim=args.min_sim,
                   min_overlap=args.min_overlap, min_height=args.min_height, tables=str(table_path) if table_map else None,
                   table_conflict=args.table_conflict, speed=args.speed, similarity=args.similarity, plan=str(plan_path) if plan else None,
                   plan_cameras=sorted(plan), max_dist=args.max_dist, reid=str(args.features or config.REID_MODEL), tracklets=len(tracklets),
                   must_links=len(must), clusters=len(clusters), multi_camera_clusters=cross, status="running")
    write_metadata(folder, details)
    with open(folder / "clusters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["global_id", "members"])
        for g in sorted(clusters):
            w.writerow([g, " ".join(f"cam{c}:{l}" for c, l in sorted(clusters[g]))])
    with ExitStack() as stack:
        sources = [stack.enter_context(open_source(argparse.Namespace(video=None, seq=args.seq, cam=c))) for c in cams]
        height = min(540, *(sizes[c][1] for c in cams))
        width, source_height = sizes[cams[0]]
        pane = (2 * round(width * height / source_height / 2), height)
        canvas = compose_panes([np.zeros((height, pane[0], 3), np.uint8)] * len(cams))
        writer = cv2.VideoWriter(str(folder / "grid.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS,
                                 (canvas.shape[1], canvas.shape[0]))
        stack.callback(writer.release)
        rows = stack.enter_context(open(folder / "tracks.csv", "w", newline=""))
        out = csv.writer(rows)
        out.writerow(["frame", "camera", "local_id", "global_id", "x1", "y1", "x2", "y2"])
        for (idx, images), log in zip(align_frames([s[3] for s in sources], cams), frames_log):
            panes = []
            for c, frame in zip(cams, images):
                for (lid, box), g in zip(log[c], frame_ids(log[c], c, alias, gid)):
                    out.writerow([idx, c, lid, g or "", *box])
                    draw_id(frame, box, c, lid, g)
                p = cv2.resize(frame, pane)
                draw_label(p, f"cam{c}  frame {idx}", 6, 24, (50, 50, 50))
                panes.append(p)
            writer.write(compose_panes(panes))
            details["frames"] = idx
    details["status"] = "complete"
    write_metadata(folder, details)
    print(publish(folder, target, "complete"))


if __name__ == "__main__":
    main()
