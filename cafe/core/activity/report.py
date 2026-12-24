"""Takip çıktısının grup aktivitesi: activity.csv, activity_stats.json ve activity.mp4."""
import json
from collections import defaultdict
from contextlib import ExitStack

import cv2
import numpy as np
import pandas as pd
import torch

from cafe import config
from cafe.core.activity.features.features import clip_features
from cafe.core.activity.features.windows import padded_windows
from cafe.core.activity.groups import STEP, embed_all, group_head, table_labels, visibility
from cafe.core.activity.grouping.common import CLASSES, load_groupnet, normalize
from cafe.core.multicam import overlay, staff, table_stats
from cafe.core.tracking import zones
from cafe.core.tracking.draw import draw_label
from cafe.core.video import compose_panes, open_frames, source_times

COLORS = {"Working": (230, 140, 40), "Eating": (60, 180, 75), "Fighting": (147, 20, 255), "Queueing": (0, 200, 255),
          "Other": (170, 170, 170), "Personel": config.ZONE_COLORS["staff"], None: (90, 90, 90)}


def camera_windows(tracks, kp_index, kpts, cam):
    """Bir kameranın tracks.csv satırları için pencereler: (x, satır indeksleri)."""
    rows = tracks[tracks.camera == cam]
    k = np.array([kp_index[(f, cam, t)] for f, t in zip(rows.frame, rows.local_id)])
    pose = {"track": rows.local_id.to_numpy(), "frame": rows.frame.to_numpy() * STEP,
            "det_box": rows[["x1", "y1", "x2", "y2"]].to_numpy(np.float32), "kpts": kpts[k],
            "matched": np.ones(len(rows), bool)}
    X, M = clip_features(pose)
    x, meta = padded_windows({"X": X, "M": M, "track": pose["track"], "frame": pose["frame"],
                              "matched": pose["matched"]}, cam, 0)
    where = {(t, f): i for i, (t, f) in enumerate(zip(pose["track"], pose["frame"]))}
    return x, rows.index.to_numpy()[[where[(t, f)] for t, f in meta[:, 2:4]]]


def predict(run_dir, groupnet=config.GROUPNET_MODEL):
    """tracks.csv satırlarına durum ve aktivite sütunları eklenmiş tablo."""
    tracks = pd.read_csv(run_dir / "tracks.csv")
    states = pd.read_csv(run_dir / "stats" / "durum.csv")
    state = {(f, g): (d, m) for f, g, d, m in zip(states.frame, states.global_id, states.durum, states.masa)}
    kp = np.load(run_dir / "keypoints.npz")
    kp_index = {(int(f), int(c), int(t)): i for i, (f, c, t) in enumerate(zip(kp["frame"], kp["camera"], kp["local_id"]))}
    net, mean, std = load_groupnet(groupnet)
    n = len(tracks)
    window = np.full(n, -1)
    xs = []
    for cam in sorted(tracks.camera.unique()):
        x, rows = camera_windows(tracks, kp_index, kp["kpts"], cam)
        window[rows] = np.arange(len(x)) + sum(len(a) for a in xs)
        xs.append(x)
    h = embed_all(net, torch.tensor(normalize(np.concatenate(xs), mean, std)))
    vis = visibility(kp["kpts"][[kp_index[(f, c, t)] for f, c, t in zip(tracks.frame, tracks.camera, tracks.local_id)]])

    staff = tracks.status.eq("staff").to_numpy()
    gid = tracks.global_id.to_numpy()
    row_state = [state.get((f, int(g)), ("diger", np.nan)) if not (np.isnan(g) or s) else (None, np.nan)
                 for f, g, s in zip(tracks.frame, gid, staff)]
    seated_table = np.array([m if d == "masa" else np.nan for d, m in row_state], float)

    groups = defaultdict(list)
    for i in np.where(~np.isnan(seated_table) & (window >= 0))[0]:
        groups[(tracks.frame[i], tracks.camera[i], int(seated_table[i]))].append(i)
    prob = np.full((n, len(CLASSES)), np.nan, np.float32)
    size = np.zeros(n)
    members = list(groups.values())
    for s in range(0, len(members), 2048):
        part = members[s:s + 2048]
        p = group_head(net, h[np.concatenate([window[m] for m in part])], [len(m) for m in part])
        for m, pr in zip(part, p):
            prob[m], size[m] = pr, len(m)

    person = defaultdict(list)
    for i in np.where(~np.isnan(prob[:, 0]))[0]:
        person[(tracks.frame[i], int(gid[i]))].append(i)
    table_frames = defaultdict(lambda: defaultdict(list))
    for (f, g), idx in person.items():
        w = vis[idx] * size[idx] + 1e-6
        table_frames[int(seated_table[idx[0]])][f].append((prob[idx] * w[:, None]).sum(0) / w.sum())
    labels = {}
    for t, by_frame in table_frames.items():
        fs = list(by_frame)
        for f, (k, p) in table_labels(fs, [np.mean(by_frame[f], 0) for f in fs]).items():
            labels[(f, t)] = (CLASSES[k], round(p, 3))

    activity, score = [], []
    for i, (d, m) in enumerate(row_state):
        if staff[i]:
            activity.append("Personel"); score.append(np.nan)
        elif d is None:
            activity.append(""); score.append(np.nan)
        elif d == "masa":
            k, p = labels.get((tracks.frame[i], int(m)), ("", np.nan))
            activity.append(k); score.append(p)
        elif d == "kuyruk":
            activity.append("Queueing"); score.append(np.nan)
        else:
            activity.append("Other"); score.append(np.nan)
    out = tracks[["frame", "time_sec", "camera", "local_id", "global_id", "status", "x1", "y1", "x2", "y2"]].copy()
    out["table"], out["activity"], out["prob"] = seated_table, activity, score
    out["camera_prob"] = [CLASSES[int(np.nanargmax(p))] if not np.isnan(p[0]) else "" for p in prob]
    return out


def stats(act):
    """Saniye olarak: kişi başına durum / aktivite süreleri (her kişi kare başına bir kez) ve masa başına grup
    aktivitesi süreleri (masa kare başına bir kez)."""
    dt = 1 / config.FPS
    one = act[act.global_id.notna() & (act.activity != "Personel")].drop_duplicates(["frame", "global_id"])
    tables = {}
    for t, g in one[one.table.notna()].drop_duplicates(["frame", "table"]).groupby("table"):
        tables[f"Masa {int(t)}"] = (g.activity.value_counts() * dt).round(1).to_dict()
    return {"kisi_saniye": (one.activity.value_counts() * dt).round(1).to_dict(), "masa_aktivite_saniye": tables}


def render(run_dir, act, info):
    cams = info["cameras"]
    times = source_times(info["sequence"]) if not info.get("videos") else None
    by_frame = {f: g for f, g in act.groupby("frame")}
    periods = pd.read_csv(run_dir / "stats" / "donemler.csv")
    full = periods[periods.durum == "dolu"]
    shared = {int(c): {int(k): int(v) for k, v in m.items()} for c, m in json.loads(
        config.seq_config(info["sequence"], "tables").read_text(encoding="utf-8")).items() if c.isdigit()}
    areas = {}
    writer, written = None, 0
    with ExitStack() as stack:
        for idx, images in open_frames(stack, info["sequence"], cams, {}):
            if idx > info["frames"]:
                break
            panes = []
            rows = by_frame.get(idx)
            now = times[idx - 1] if times else (idx - 1) / config.FPS
            occupied = {int(m) for m, a, b in zip(full.masa, full.baslangic_sn, full.bitis_sn) if a <= now + 1e-6 < b}
            for c, frame in zip(cams, images):
                if c not in areas:
                    path = config.zones_path(info["sequence"], c)
                    areas[c] = zones.load(path if path.is_file() else None, list(frame.shape[1::-1]))
                h = 540
                k = h / frame.shape[0]
                pane = cv2.resize(frame, (2 * round(frame.shape[1] * k / 2), h))
                overlay.draw_tables(pane, overlay.table_polygons(areas[c], shared.get(c, {}), k), occupied)
                if rows is not None:
                    for r in rows[rows.camera == c].itertuples():
                        activity = r.activity if isinstance(r.activity, str) else ""
                        color = COLORS.get(activity or None, COLORS[None])
                        g = "" if np.isnan(r.global_id) else f"G{int(r.global_id)} "
                        if activity == "Personel":
                            text = f"{g}Personel"
                        elif not np.isnan(r.table) and activity:
                            text = f"{g}M{int(r.table)} {activity} {r.prob:.2f}"
                        else:
                            text = f"{g}{activity}".strip()
                        overlay.draw_box(pane, (r.x1 * k, r.y1 * k, r.x2 * k, r.y2 * k), text, color)
                draw_label(pane, f"cam{c}  frame {idx}", 6, 24, (50, 50, 50))
                panes.append(pane)
            canvas = compose_panes(panes)
            if writer is None:
                writer = cv2.VideoWriter(str(run_dir / "activity.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS,
                                         (canvas.shape[1], canvas.shape[0]))
                stack.callback(writer.release)
            repeat = max(1, round(times[idx] * config.FPS) - written) if times and idx < len(times) else 1
            for _ in range(repeat):
                writer.write(canvas)
            written += repeat


def produce(folder):
    """Takip çıktısına personel ayrıntısı, istatistik, aktivite ve sunum videosunu ekler."""
    print("personel parçaları / ayna:", staff.refine(folder), flush=True)
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    table_stats.compute(folder, min_wait=config.QUEUE_MIN_SEC, name=folder.name)
    rows = predict(folder)
    rows.to_csv(folder / "activity.csv", index=False)
    (folder / "activity_stats.json").write_text(json.dumps(stats(rows), indent=1, ensure_ascii=False),
                                                encoding="utf-8")
    render(folder, rows, info)
