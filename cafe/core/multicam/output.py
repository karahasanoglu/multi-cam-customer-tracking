"""Çok kameralı takibin çıktısı: video, tracks.csv, run.json ve istatistikler."""
import colorsys
import traceback
from collections import Counter
from contextlib import ExitStack

import cv2
import numpy as np
import pandas as pd

from cafe import config
from cafe.core.multicam import table_stats, tracklet_ids
from cafe.core.multicam.resolve import resolve_ids
from cafe.core.tracking import zones
from cafe.core.tracking.draw import draw_label
from cafe.core.tracking.runtime_io import open_csv, publish, write_metadata
from cafe.core.video import compose_panes, open_frames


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


def fused_table_counts(records, gids, staff_ids, clock, evidence, rig, cams):
    """{(kare, kamera): [yerel masa, ...]}: table_stats ile aynı ortak oturuş kararından, her oturan kişi için o
    kameradaki karşılık gelen yerel masa."""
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
    """Video (paired.mp4 / grid.mp4) ve tracks.csv: write_frame(kare, görüntüler, {kamera: [(yerel, ortak kimlik, yerel
    masa, ortak masa, duruş, bölge, ham kutu)]}). staff_ids sonradan doldurulabilir (çizimde okunur)."""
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
        """Draw and write one frame. entries: {camera: [(local id, global id, local table, shared table, posture, zone,
        raw box)]}."""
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
        repeat = max(1, round(times[idx] * config.FPS) - written[0]) if times and idx < len(times) else 1
        for _ in range(repeat):
            writer.write(compose_panes(panes))
        written[0] += repeat
        details["frames"] = idx

    return write_frame


def finalize(folder, seq, cams, videos, last, records, keypoints, evidence, matcher, scene_cuts, occupancies, seated,
             times, rig, areas, sizes, details, model, cluster_cfg, shown_ids, counts):
    """Kesit sonu: ortak kimlikler bütün kesitin kanıtıyla yeniden belirlenir (tracklet_ids, ya da model None ise
    offline_ids), personel bulunur ve birleştirilir, sonra video ve tracks.csv kaynaklar ikinci kez okunarak
    yazılır. records: (kare, kamera, yerel, ham kimlik, yerel masa, ortak masa, duruş, bölge, ham kutu); keypoints:
    (kare, kamera, yerel, ham keypoint'ler)."""
    with ExitStack() as outputs:
        staff_ids = set()
        write_frame = frame_writer(outputs, folder, cams, sizes, times, staff_ids, details, shown_ids, counts)
        evidence.save(folder / "evidence.npz")
        np.savez_compressed(folder / "keypoints.npz", frame=np.array([k[0] for k in keypoints], np.int32),
                            camera=np.array([k[1] for k in keypoints], np.int16),
                            local_id=np.array([k[2] for k in keypoints], np.int32),
                            kpts=np.stack([k[3] for k in keypoints]) if keypoints
                            else np.zeros((0, 17, 3), np.float32))
        clock =({i: t for i, t in enumerate(times, 1)} if times
                 else {f: (f - 1) / config.FPS for f in range(1, last + 1)})
        corrected, found_staff = resolve_ids(records, evidence, matcher.merges, matcher.relabels, scene_cuts, clock, seq,
                                             areas, model, cluster_cfg, details, folder)
        staff_ids.update(found_staff)
        by_frame = {}
        for (idx, c, local, _, *rest), gid in zip(records, corrected):
            by_frame.setdefault(idx, {k: [] for k in cams})[c].append((local, int(gid), *rest))
        empty_frames = max(1, round(config.TABLE_EMPTY_SEC * config.FPS))
        staff_free = {c: zones.TableOccupancy(areas[c].get("table", {}), empty_frames) for c in cams}
        fused = fused_table_counts(records, corrected, staff_ids, clock, evidence, rig, cams)
        with ExitStack() as again:
            for idx, images in open_frames(again, seq, cams, videos):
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
    except Exception as exc:
        details["stats_error"] = str(exc)
        details["stats_traceback"] = traceback.format_exc()
        print("istatistik üretilemedi:", exc)
    write_metadata(folder, details)
    print(publish(folder, target, "complete"))
