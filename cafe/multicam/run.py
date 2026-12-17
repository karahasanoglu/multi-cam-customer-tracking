"""Çok kameralı takip: kamera başına poz, ReID, yerel takip ve duruş; kameralar arası ortak kimlik (WorldTracker);
video (paired.mp4 / grid.mp4), tracks.csv, run.json ve masa / kuyruk istatistikleri (stats/).

Varsayılan çevrimdışı kipte ortak kimlikler kesit bittikten sonra bütün kesitin kanıtıyla yerel iz düzeyinde yeniden
belirlenir (cafe/multicam/tracklet_ids.py; kenar ağırlıkları etiketsiz, kesitin kendisinden öğrenilir: cafe/multicam/pair_llr.py;
--pair-model logistic GT ile öğrenilmiş cafe/multicam/pair_model.json'ı kullanır; --legacy-ids eski düzeltme,
cafe/multicam/offline_ids.py) ve video ile tracks.csv kaynaklar ikinci kez okunarak yazılır; kanıt evidence.npz +
evidence_meta.json olarak saklanır (kimlik adımı GPU'suz yeniden çalıştırılabilir). Etiketsiz
öz-tutarlılık metrikleri (cafe/multicam/qa.py) run.json'a ve qa.json'a yazılır. --online her kareyi --lag kare gecikmeyle hemen
yazar (canlı).

    python -m cafe.multicam.run --seq D_k01 --cams 15 16
"""
import argparse
import colorsys
import csv
import json
import queue
import threading
import traceback
from collections import Counter, deque
from contextlib import ExitStack
from itertools import chain, zip_longest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from cafe import config
from cafe.multicam import offline_ids, qa, staff, table_stats, tracklet_ids
from cafe.multicam.camera_model import load_sequence_rig, table_conflicts, table_plan_centres
from cafe.multicam.lens import undistort_points
from cafe.multicam.world_tracking import SETTINGS, WorldTracker, observe
from cafe.tracking import zones
from cafe.tracking.common import Scene, detect_many
from cafe.tracking.draw import draw_label
from cafe.tracking.reid import ReID
from cafe.tracking.run import make_step
from cafe.tracking.runtime_io import open_csv, open_source, publish, staging_directory, write_metadata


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


def draw_id(frame, box, cam, local, gid, is_staff=False):
    """gid None: kimliksiz kutu (gri, G etiketi yok). is_staff: kayıtlı personel (mor, "G<n> Personel")."""
    if gid is None:
        color = (128, 128, 128)
    elif is_staff:
        color = config.ZONE_COLORS["staff"]
    else:
        rgb = colorsys.hsv_to_rgb((gid * .618034) % 1, .85, .85)
        color = tuple(round(c * 255) for c in reversed(rgb))
    x, y, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x, y), (x2, y2), color, 3)
    if gid is not None:
        draw_label(frame, f"G{gid} Personel" if is_staff else f"G{gid}", x, y, color)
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


def prefetch(items, work, depth=3):
    """(item, work(item)) for each item; iterating items and work run in a background thread up to depth items ahead
    (frame decoding and GPU inference release the GIL, so they overlap with the caller's CPU work). Exceptions are
    re-raised in the caller."""
    q, stop, end = queue.Queue(depth), threading.Event(), object()

    def produce():
        try:
            for item in items:
                result = (item, work(item))
                while not stop.is_set():
                    try:
                        q.put(result, timeout=.1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    return
            q.put(end)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            q.put(exc)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    try:
        while True:
            got = q.get()
            if got is end:
                return
            if isinstance(got, BaseException):
                raise got
            yield got
    finally:
        stop.set()


def open_frames(stack, args, cams, videos):
    """Synchronised (frame number, [image per camera]) from the dataset frames or from one video per camera."""
    sources = [stack.enter_context(open_source(argparse.Namespace(video=str(videos[c]) if videos else None,
                                                                   seq=args.seq, cam=c))) for c in cams]
    streams = [renumber(s[3]) for s in sources] if videos else [s[3] for s in sources]
    return align_frames(streams, cams, strict=not videos)


def fused_table_counts(records, gids, staff_ids, clock, evidence, rig, cams):
    """{(kare, kamera): [yerel masa, ...]}: table_stats ile aynı ortak oturuş kararından, her oturan kişi için o
    kameradaki karşılık gelen yerel masa. Ortak masa eşlemesi yoksa None (paneller kamera-yerel sayıyı gösterir)."""
    t = pd.DataFrame([(r[0], r[1], r[2], g, r[4], r[5], r[6], r[8][1], r[8][3]) for r, g in zip(records, gids)],
                     columns=["frame", "camera", "local_id", "global_id", "local_table", "shared_table", "posture",
                              "y1", "y2"])
    t = t[(t.global_id != tracklet_ids.NO_ID) & ~t.global_id.isin(list(staff_ids))].copy()
    t[["local_table", "shared_table"]] = t[["local_table", "shared_table"]].apply(pd.to_numeric, errors="coerce")
    if t.empty or t.shared_table.isna().all():
        return None
    t["time_sec"] = t.frame.map(clock).astype(float)
    durations = table_stats.frame_durations(t)
    times = t.groupby("frame").time_sec.first().sort_index()
    start, end = float(times.min()), float(times.max() + durations.iloc[-1])
    heights = table_stats.shoulder_heights(t, evidence.all_rows())
    _, seat, _, column = table_stats.seats(t, durations, times, start, end, 5.0, heights)
    if column != "shared_table":
        return None
    local_of = {c: {shared: local for local, shared in rig.tables[c].items()} for c in cams}
    out = {}
    for f, table in zip(seat.frame.astype(int), seat.table.astype(int)):
        for c in cams:
            if table in local_of[c]:
                out.setdefault((f, c), []).append(local_of[c][table])
    return out


def frame_writer(outputs, folder, cams, sizes, times, staff_ids, details, shown_ids, counts):
    """Video (paired.mp4 / grid.mp4) ve tracks.csv: write_frame(kare, görüntüler, {kamera: [(yerel, ortak kimlik,
    yerel masa, ortak masa, duruş, bölge, ham kutu)]}). staff_ids sonradan doldurulabilir (çizimde okunur)."""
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
    written = [0]

    def write_frame(idx, images, entries):
        """Draw and write one frame. entries: {camera: [(local id, global id, local table, shared table,
        posture, zone, raw box)]}."""
        seconds = times[idx - 1] if times else (idx - 1) / config.FPS
        spread = Counter(g for c in cams for g in {e[1] for e in entries[c]})
        panes = []
        for c, frame in zip(cams, images):
            for local, gid, table, shared, posture, zone, raw in entries[c]:
                counts["rows"] += 1
                known = gid != tracklet_ids.NO_ID
                rows.writerow([idx, round(seconds, 3), c, local, gid if known else "", table or "",
                               shared or "", ("staff" if gid in staff_ids else "confirmed" if spread[gid] > 1
                                              else "single") if known else "",
                               posture, zone, *(round(float(v), 1) for v in raw)])
                draw_id(frame, raw, c, local, gid if known else None, gid in staff_ids)
                if known:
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

    return write_frame


def resolve_ids(records, evidence, matcher_merges, relabels, scene_cuts, clock, seq, areas, model, cluster_cfg,
                details, folder=None, log=print):
    """Kimlik adımı: ortak kimlikler bütün kanıtla yeniden belirlenir (tracklet_ids; model None ise offline_ids),
    personel bulunur (kayıt ya da kasa arkası) ve birleştirilir, personele katılmış oturan parçalar ayrılır.
    records: (kare, kamera, yerel, ham kimlik, yerel masa, ortak masa, duruş, bölge, ham kutu). Dönüş: (her kayıt için
    kimlik, personel kimlikleri). details güncellenir; folder verilirse qa.json yazılır. Canlı işleme
    (cafe/dashboard/live.py) bunu o ana kadarki veriyle periyodik çağırır."""
    raw_ids = pd.DataFrame([r[:4] for r in records], columns=["frame", "camera", "local_id", "gid"])
    staff_ids = set()
    if model:
        corrected, report = tracklet_ids.assign(raw_ids, evidence, model, relabels, scene_cuts,
                                                clock, cfg=cluster_cfg,
                                                staff=staff.zone_observations(pd.DataFrame(
                                                    [(r[0], r[1], r[2], *r[8]) for r in records],
                                                    columns=["frame", "camera", "local_id", "x1", "y1",
                                                             "x2", "y2"]), seq))
        corrected = pd.Series(corrected, index=raw_ids.index)
    else:
        corrected, report = offline_ids.correct(raw_ids, matcher_merges, relabels, config.FPS)
    if folder is not None:
        details["qa"] = qa.compute(raw_ids, corrected.to_numpy(), evidence, clock, scene_cuts)
        (folder / "qa.json").write_text(json.dumps(details["qa"], indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    report["id_changes_in_local_tracks"] = dict(before=offline_ids.id_changes(raw_ids, raw_ids.gid),
                                                after=offline_ids.id_changes(raw_ids, corrected))
    details["id_corrections"] = report
    registry = staff.load_registry(staff.venue_of(seq))
    if registry["people"]:
        ids = raw_ids.assign(global_id=corrected.to_numpy())
        found = staff.detect(staff.prototypes(evidence, ids[ids.global_id != tracklet_ids.NO_ID]),
                             registry)
        staff_ids.update(found)
        details["staff"] = {str(g): v for g, v in found.items()}
        log("personel:", {f"G{g}": v["name"] for g, v in found.items()} or "yok")
    # Kayıtta tanınmayan personel (ör. C karavan baristası cam10'da pencerede küçük, temiz görünüşü yok):
    # kutularının en az STAFF_MIN_RATIO'su kasanın arkasında ya da personel bölgesinde (A cam2 kasiyeri)
    # olan kimlik personeldir.
    behind, seen = Counter(), Counter()
    for (idx, c, local, _, *rest), gid in zip(records, corrected):
        if gid != tracklet_ids.NO_ID:
            seen[gid] += 1
            behind[gid] += zones.is_staff(areas[c], rest[-1])
    counter_staff = {int(g) for g, n in seen.items() if n >= config.STAFF_MIN_FRAMES
                     and behind[g] >= config.STAFF_MIN_RATIO * n} - set(staff_ids)
    if counter_staff:
        staff_ids.update(counter_staff)
        details.setdefault("staff", {}).update({str(g): {"name": "kasa arkası"} for g in counter_staff})
        log("kasa arkasındaki personel:", sorted(f"G{g}" for g in counter_staff))
    # Bir personel tek kimlik: aynı personelin kamera parçaları birleşir, kimliksiz kalmış personel izleri
    # personele katılır (cafe/multicam/staff.py consolidate).
    if staff_ids:
        merged, staff_report = staff.consolidate(
            raw_ids, corrected.to_numpy(), [zones.is_staff(areas[r[1]], r[-1]) for r in records],
            {int(g): v["name"] for g, v in details["staff"].items()}, evidence, registry)
        corrected = pd.Series(merged, index=raw_ids.index)
        staff_ids.intersection_update(staff_report["staff"])
        details["staff"] = {g: v for g, v in details["staff"].items() if int(g) in staff_ids}
        details["staff_consolidation"] = staff_report
        log("personel birleştirme:", staff_report)
    # Personel kimliğine katılmış, masada oturan kısa yerel iz parçası personel değildir: kimliksiz
    # bırakılır (A_s02 cam2: masa 5'te oturan kişi 12 kare baristanın kimliğini alıyordu).
    piece, sat = Counter(), Counter()
    for (idx, c, local, _, table, _s, posture, *_r), gid in zip(records, corrected):
        if gid in staff_ids:
            piece[c, local, gid] += 1
            sat[c, local, gid] += table is not None and posture == "Sitting"
    seated_pieces = {k for k, n in piece.items() if sat[k] >= .5 * n}
    if seated_pieces:
        corrected = pd.Series([tracklet_ids.NO_ID if (r[1], r[2], g) in seated_pieces else g
                               for r, g in zip(records, corrected)], index=raw_ids.index)
        log("personelden ayrılan oturan parçalar:",
              sorted(f"cam{c}:{l} (G{g})" for c, l, g in seated_pieces))
    return corrected.to_numpy(), staff_ids


def finalize(folder, seq, cams, videos, last, records, keypoints, evidence, matcher, scene_cuts, occupancies, seated,
             times, rig, areas, sizes, details, model, cluster_cfg, shown_ids, counts):
    """Kesit sonu: ortak kimlikler bütün kesitin kanıtıyla yeniden belirlenir (tracklet_ids, ya da model None ise
    offline_ids), personel bulunur ve birleştirilir, sonra video ve tracks.csv kaynaklar ikinci kez okunarak yazılır.
    records: (kare, kamera, yerel, ham kimlik, yerel masa, ortak masa, duruş, bölge, ham kutu); keypoints: (kare, kamera,
    yerel, ham keypoint'ler). Canlı işleme de (cafe/dashboard/live.py) kendi topladığıyla bunu çağırır."""
    with ExitStack() as outputs:
        staff_ids = set()  # kayıtlı personele uyan kimlikler (kimlik adımından sonra dolar)
        write_frame = frame_writer(outputs, folder, cams, sizes, times, staff_ids, details, shown_ids, counts)
        evidence.save(folder / "evidence.npz")
        np.savez_compressed(folder / "keypoints.npz", frame=np.array([k[0] for k in keypoints], np.int32),
                            camera=np.array([k[1] for k in keypoints], np.int16),
                            local_id=np.array([k[2] for k in keypoints], np.int32),
                            kpts=np.stack([k[3] for k in keypoints]) if keypoints
                            else np.zeros((0, 17, 3), np.float32))
        clock =({i: t for i, t in enumerate(times, 1)} if times
                 else {f: (f - 1) / config.FPS for f in range(1, last + 1)})
        raw_ids = pd.DataFrame([r[:4] for r in records], columns=["frame", "camera", "local_id", "gid"])
        corrected, found_staff = resolve_ids(records, evidence, matcher.merges, matcher.relabels, scene_cuts, clock, seq,
                                             areas, model, cluster_cfg, details, folder)
        staff_ids.update(found_staff)
        by_frame = {}
        for (idx, c, local, _, *rest), gid in zip(records, corrected):
            by_frame.setdefault(idx, {k: [] for k in cams})[c].append((local, int(gid), *rest))
        # Personel masada oturan sayılmaz: doluluk personelsiz yeniden hesaplanır.
        empty_frames = max(1, round(config.TABLE_EMPTY_SEC * config.FPS))
        staff_free = {c: zones.TableOccupancy(areas[c].get("table", {}), empty_frames) for c in cams}
        # Paneller istatistiklerle aynı ortak kararı gösterir: kameraların çoğunluğuyla oturan kişi (eşitlikte
        # omuz yüksekliği), ortak masasına; tek kameranın duruş ya da masa hatası panelde sayı oynatmaz.
        fused = fused_table_counts(records, corrected, staff_ids, clock, evidence, rig, cams)
        with ExitStack() as again:
            for idx, images in open_frames(again, SimpleNamespace(seq=seq), cams, videos):
                if idx > last:
                    break
                for c, frame in zip(cams, images):
                    occupancy = occupancies[(idx, c)]
                    if fused is not None:
                        occupancy = staff_free[c](fused.get((idx, c), []))
                    elif staff_ids:
                        gid_of = {e[0]: e[1] for e in by_frame.get(idx, {}).get(c, [])}
                        occupancy = staff_free[c]([t for tid, t in seated[(idx, c)]
                                                   if gid_of.get(tid) not in staff_ids])
                    zones.draw(frame, areas[c], occupancy)
                write_frame(idx, images, by_frame.get(idx, {k: [] for k in cams}))
        if details["frames"] != last:
            raise ValueError(f"İkinci geçişte {details['frames']} kare okundu, ilk geçişte {last}")


def complete(folder, target, details, shown_ids, counts, matcher, scene_cuts):
    """Takip çıktısını tamamlar: run.json, masa / kuyruk istatistikleri (stats/) ve yayın."""
    details.update(status="complete", global_ids=len(shown_ids), observations=counts["rows"], scene_cuts=scene_cuts,
                   link_breaks=matcher.breaks, merges=matcher.merges, relabels=matcher.relabels)
    try:
        table_stats.compute(folder, name=target.name)
    except Exception as exc:  # the tracking output is published anyway
        details["stats_error"] = str(exc)
        details["stats_traceback"] = traceback.format_exc()
        print("istatistik üretilemedi:", exc)
    write_metadata(folder, details)
    print(publish(folder, target, "complete"))


def run(args):
    """args.online: write each frame args.lag frames late as it is processed (live). Otherwise (default) the global IDs
    are resolved once the whole clip is known (tracklet_ids, or offline_ids with --legacy-ids) and the video and
    tracks.csv are written in a second pass over the sources."""
    cams = args.cams
    online = getattr(args, "online", False)
    target = config.OUT_DIR / "multicam" / "_".join([args.seq, *(f"cam{c:02d}" for c in cams),
                                                     *([args.tag] if args.tag else [])])
    cameras = args.cameras or config.seq_config(args.seq, "cameras")
    with ExitStack() as stack:
        videos = dict(zip(cams, args.videos)) if args.videos else {}
        frames = open_frames(stack, args, cams, videos)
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
                  f"yanlış olabilir (python -m cafe.tools.match_tables --seq {args.seq} --geometry)")
        device = 0 if torch.cuda.is_available() else "cpu"
        models = YOLO(str(config.POSE_MODEL)), ReID(device, args.reid)
        # Kameralar arası eşleme için ayrı görünüş modeli (yerel takip kendi modeliyle kalır).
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
                    """Online: one buffered frame. IDs merged since then are drawn as their survivor; queue
                    corrections are drawn from the moment the person left the queue."""
                    idx, images, entries = item
                    fixes = {(r["camera"], r["local_id"], r["old"]): r["new"] for r in matcher.relabels
                             if r["since"] <= idx < r["frame"]}
                    write_frame(idx, images, {c: [(e[0], matcher.resolve(fixes.get((c, e[0], e[1]), e[1])), *e[2:])
                                                  for e in entries[c]] for c in cams})

                buffer, records, occupancies, seated = deque(), [], {}, {}
                keypoints = []  # (kare, kamera, yerel id, ham keypoint'ler): aktivite tanıma için (cafe/multicam/activity.py)
                cut_detector, scene_cuts = tracklet_ids.CutDetector(), []
                def infer(item):
                    """Tüm kameraların pose ve ReID'si tek toplu geçişte: {kamera: (tespitler, ReID vektörleri)}."""
                    images = item[1]
                    found = detect_many(models[0], images, config.IMGSZ, device, [areas[c] for c in cams])
                    embs = models[1].many(images, [d for d, _ in found])
                    return {c: (f, e) for c, f, e in zip(cams, found, embs)}

                # Kare okuma ve GPU çıkarımı arka iş parçacığında bir sonraki kare için yürür; bu iş parçacığı takip,
                # kanıt ve çizimi yapar (ikisi üst üste biner).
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
                        entries[c] = [(o.local_id, table, o.shared_table, o.posture, zone_of(areas[c], box), box)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seq", default="D_s01")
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
                             "logistic (GT ile öğrenilmiş cafe/multicam/pair_model.json, karşılaştırma için)")
    parser.add_argument("--legacy-ids", action="store_true",
                        help="çevrimdışı kipte yerel iz kümelemesi yerine eski kimlik düzeltmesini (offline_ids) kullan")
    args = parser.parse_args()
    if len(set(args.cams)) != len(args.cams) or not 2 <= len(args.cams) <= 4:
        parser.error("2-4 farklı kamera gerekli")
    if args.videos and len(args.videos) != len(args.cams):
        parser.error("--videos, --cams ile aynı sayıda olmalı")
    run(args)
