"""Dashboard verisi: çok kameralı çıktılardan (outputs/multicam/<ad>) tarayıcı arayüzünün okuduğu dosyalar.

    python -m cafe.offline.build                       # aktivitesi olan bütün çıktılar
    python -m cafe.offline.build --runs A_s02_cam01_cam02_cam03_cam04_act
"""
import json
import shutil
import subprocess

import cv2
import numpy as np
import pandas as pd

from cafe import config
from cafe.core import clips
from cafe.core.multicam.tracklet_ids import OBS_COLS, ROW_COLS, Evidence
from cafe.core.results import plan
from cafe.core.tracking import zones
from cafe.core.video import GridWriter, compose_panes, frame_path

OUT = config.OUT_DIR / "dashboard"
PANE = (960, 540)
SEGMENT_GAP = 1.0  # sn; kişinin bir kameradaki görünme aralıkları bundan kısa kopuklukla bölünmez
THUMB_H = 200


def segments(times, gap=SEGMENT_GAP):
    """Sıralı zamanlardan [başlangıç, bitiş] aralıkları."""
    times = np.sort(np.asarray(times, float))
    if not len(times):
        return []
    cuts = np.flatnonzero(np.diff(times) > gap) + 1
    return [[round(float(p[0]), 2), round(float(p[-1]) + 1 / config.FPS, 2)] for p in np.split(times, cuts)]


def positions_of(run, known):
    """{kare: [[gid, x, y], ...]} zemin planında (m): kişinin kameralar arası üçgenlenen konumu (uyuşan gözlem
    çiftlerinin medyanı), yoksa tek görüş zemin noktalarının medyanı; kişi başına sıçrama filtresi ve yumuşatma."""
    try:
        ev = Evidence.load_run(run)
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return {}
    ids = known[["frame", "camera", "local_id", "global_id"]]
    obs = ev.observations()[0]
    o = pd.DataFrame(obs[:, [OBS_COLS.index(k) for k in ("frame", "cam", "local", "fx", "fy")]],
                     columns=["frame", "camera", "local_id", "x", "y"]).dropna()
    o = o.astype({"frame": int, "camera": int, "local_id": int}).merge(ids, on=["frame", "camera", "local_id"])
    single = o.groupby(["frame", "global_id"])[["x", "y"]].median()
    rows = ev.all_rows()
    tri = pd.DataFrame(columns=["x", "y"])
    if len(rows):
        r = pd.DataFrame(rows[:, [ROW_COLS.index(k) for k in ("frame", "cam_a", "local_a", "result", "x", "y")]],
                         columns=["frame", "camera", "local_id", "result", "x", "y"])
        r = r[(r.result > 0) & r.x.notna()].astype({"frame": int, "camera": int, "local_id": int})
        tri = r.merge(ids, on=["frame", "camera", "local_id"]).groupby(["frame", "global_id"])[["x", "y"]].median()
    both = tri.combine_first(single).reset_index()
    xy = plan.smooth_tracks(both.frame.to_numpy(), both.global_id.to_numpy(), both[["x", "y"]].to_numpy(float))
    out = {}
    for f, g, (x, y) in zip(both.frame, both.global_id, xy):
        if np.isfinite(x):
            out.setdefault(int(f), []).append([int(g), round(float(x), 2), round(float(y), 2)])
    return out


def clean_grid(seq, cams, times, path):
    """Kesitin karelerinden üzerinde çizim olmayan dörtlü video."""
    writer = GridWriter(path, times)
    try:
        for f in range(1, len(times) + 1):
            panes = [cv2.imread(str(frame_path(seq, c, f)), cv2.IMREAD_REDUCED_COLOR_2) for c in cams]
            writer.write(f, compose_panes([cv2.resize(p, PANE) if p.shape[1::-1] != PANE else p for p in panes]))
    finally:
        writer.close()


def camera_images(out, info, sizes, middle):
    """Kamera önizlemesi ve bölgeleri çizili ROI görüntüsü (klibin ortasındaki kareden)."""
    (out / "cams").mkdir(exist_ok=True)
    path = config.seq_config(info["sequence"], "tables")
    shared = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for c in info["cameras"]:
        img = cv2.imread(str(frame_path(info["sequence"], c, middle)))
        if img is None:
            continue
        cv2.imwrite(str(out / "cams" / f"cam{c:02d}.jpg"), cv2.resize(img, (480, 270)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        path = config.zones_path(info["sequence"], c)
        area = zones.load(path if path.is_file() else None, sizes[c])
        roi = img.copy()
        zones.draw(roi, area)
        for t, poly in area.get("table", {}).items():
            x, y = poly.mean(0).astype(int)
            name = f"T{shared.get(str(c), {}).get(str(t), t):02d}"
            cv2.putText(roi, name, (x - 25, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 5)
            cv2.putText(roi, name, (x - 25, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 120, 60), 2)
        cv2.imwrite(str(out / "cams" / f"cam{c:02d}_roi.jpg"), cv2.resize(roi, (960, 540)),
                    [cv2.IMWRITE_JPEG_QUALITY, 82])


def person_thumbs(out, seq, rows, size):
    """Kişinin her kamerada en büyük (kenara değmeyen) kutusundan kırpıntı: [{kamera, zaman, dosya}]."""
    (out / "people").mkdir(exist_ok=True)
    w, h = size
    thumbs = []
    for c, g in rows.groupby("camera"):
        inside = g[(g.x1 > 2) & (g.y1 > 2) & (g.x2 < w - 2) & (g.y2 < h - 2)]
        g = inside if len(inside) else g
        r = g.loc[((g.x2 - g.x1) * (g.y2 - g.y1)).idxmax()]
        img = cv2.imread(str(frame_path(seq, int(c), r.frame)))
        if img is None:
            continue
        x1, y1, x2, y2 = (int(v) for v in (r.x1, r.y1, r.x2, r.y2))
        pad = int(.08 * (y2 - y1))
        crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * THUMB_H / crop.shape[0])), THUMB_H))
        name = f"G{int(r.global_id)}_cam{int(c):02d}.jpg"
        cv2.imwrite(str(out / "people" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
        thumbs.append({"cam": int(c), "t": round(float(r.time_sec), 1), "src": f"people/{name}"})
    return thumbs


FRAGMENT_SEC = 60.0
FRAGMENT_CONFIRMED = .1  # karelerinin bu oranından azında birden çok kamerada doğrulanmış kimlik parçadır


def fragments(known, staff):
    """Kişi listesine girmeyecek kimlik parçaları: tek kamerada kısa süre görülüp hiçbir kişiye bağlanamamış izler
    (örtüşmede takipçinin ayırdığı iz, kalabalık sırada kopan iz, kenardan geçen yanlış tespit)."""
    g = known[~known.global_id.isin(staff)].groupby("global_id")
    confirmed = g.status.apply(lambda s: (s == "confirmed").mean())
    span = g.time_sec.max() - g.time_sec.min()
    return set(confirmed[(confirmed < FRAGMENT_CONFIRMED) & (span < FRAGMENT_SEC)].index.astype(int))


def groups_of(periods, sittings):
    """Masa grupları: masanın her dolu dönemi bir gruptur; büyüklüğü o dönemde aynı anda oturan en çok kişi."""
    out = []
    for r in periods[periods.durum == "dolu"].itertuples():
        s = sittings[(sittings.masa == r.masa) & (sittings.baslangic_sn < r.bitis_sn) & (sittings.bitis_sn > r.baslangic_sn)]
        if len(s):
            size = max(int(((s.baslangic_sn <= t) & (s.bitis_sn > t)).sum()) for t in s.baslangic_sn)
            out.append({"table": int(r.masa), "start": float(r.baslangic_sn), "end": float(r.bitis_sn), "size": size,
                        "people": sorted({int(g) for g in s.global_id})})
    return out


KINDS = {"diger": 0, "masa": 1, "kuyruk": 2}   # boxes.json'daki durum; 3 personel


def boxes_of(tracks, state, staff, cams, sizes, frames):
    """Kare sırasıyla kutular: [[kamera sırası, numara, x1, y1, x2, y2 (görüntünün 1/10000'i), durum, masa], ...]."""
    t = tracks[tracks.global_id.notna() & (tracks.global_id != 0)]
    by = {}
    for f, c, g, x1, y1, x2, y2 in zip(t.frame, t.camera, t.global_id, t.x1, t.y1, t.x2, t.y2):
        d, m = state.get((int(f), int(g)), ("diger", None))
        w, h = sizes[int(c)]
        by.setdefault(int(f), []).append([cams.index(int(c)), int(g), round(1e4 * x1 / w), round(1e4 * y1 / h),
                                          round(1e4 * x2 / w), round(1e4 * y2 / h), 3 if int(g) in staff else KINDS.get(d, 0), m or 0])
    return [by.get(int(f), []) for f in frames]


def table_spots(seq, cams, sizes):
    """Masa numarasının her kamerada yazılacağı yer: kamera sırasıyla {ortak masa: [x, y] (görüntünün 1/10000'i)}."""
    path = config.seq_config(seq, "tables")
    shared = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    out = []
    for c in cams:
        area = config.zones_path(seq, c)
        area = zones.load(area if area.is_file() else None, sizes[c])
        w, h = sizes[c]
        out.append({str(shared.get(str(c), {}).get(str(t), t)): [round(1e4 * float(p[:, 0].mean()) / w), round(1e4 * float(p[:, 1].mean()) / h)]
                    for t, p in area.get("table", {}).items()})
    return out


def build(run, out=None, video=None, extra=None):
    """run: çıktı klasörü; out: yazılacak klasör (varsayılan outputs/dashboard/clips/<ad>); video: hazır dörtlü görüntü
    (canlı oturum), yoksa karelerden üretilir; extra: meta.json'a eklenecek alanlar."""
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    seq, cams = info["sequence"], info["cameras"]
    sizes = {int(c): s for c, s in json.loads((run / "evidence_meta.json").read_text(encoding="utf-8"))["sizes"].items()}
    out = out or OUT / "clips" / run.name
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        if f.name != "grid.mp4":
            shutil.rmtree(f) if f.is_dir() else f.unlink()

    tracks = pd.read_csv(run / "tracks.csv")
    state = pd.read_csv(run / "stats" / "durum.csv")
    act_path = run / "activity.csv"
    act = pd.read_csv(act_path) if act_path.exists() else None
    periods = pd.read_csv(run / "stats" / "donemler.csv")
    tables_csv = pd.read_csv(run / "stats" / "masalar.csv")
    sittings = pd.read_csv(run / "stats" / "oturuslar.csv")
    waits = pd.read_csv(run / "stats" / "kuyruk.csv")
    staff = {int(g) for g in info.get("staff", {})}

    times = tracks.groupby("frame").time_sec.first().sort_index()
    frames = times.index.to_numpy()
    duration = float(times.iloc[-1] + 1 / config.FPS)
    known = tracks[tracks.global_id.notna()].assign(global_id=lambda d: d.global_id.astype(int))
    pieces = fragments(known, staff)
    known = known[~known.global_id.isin(pieces)]
    sittings, waits = sittings[~sittings.global_id.isin(pieces)], waits[~waits.global_id.isin(pieces)]
    guests = known[~known.global_id.isin(staff)]

    geometry = plan.geometry(seq, cams, sizes)
    plan_tables = geometry["tables"] if geometry else {}
    positions = positions_of(run, known)

    st = {(int(f), int(g)): (d, None if pd.isna(m) else int(m)) for f, g, d, m in
          zip(state.frame, state.global_id, state.durum, state.masa)}
    table_act = {}
    if act is not None:
        a = act[act.table.notna() & act.activity.notna() & (act.activity != "")].drop_duplicates(["frame", "table"])
        table_act = {(int(f), int(t)): [k, None if pd.isna(p) else round(float(p), 2)]
                     for f, t, k, p in zip(a.frame, a.table, a.activity, a.prob)}
    all_tables = sorted(set(tables_csv.masa.astype(int)) | set(plan_tables))
    full = periods[periods.durum == "dolu"]
    seen_so_far, timeline = set(), []
    present = guests.groupby("frame").global_id.apply(lambda s: sorted(set(s)))
    for f, t in times.items():
        people = present.get(f, [])
        seen_so_far.update(people)
        occupied = [int(m) for m, s, e in zip(full.masa, full.baslangic_sn, full.bitis_sn) if s <= t < e]
        states = [st.get((int(f), g), ("diger", None)) for g in people]
        timeline.append({
            "f": int(f), "t": round(float(t), 2), "people": len(people), "seen": len(seen_so_far),
            "seated": sum(d == "masa" for d, _ in states), "queue": sum(d == "kuyruk" for d, _ in states),
            "occ": occupied,
            "act": {str(m): table_act[(int(f), m)] for m in all_tables if (int(f), m) in table_act},
            "pos": [[g, x, y, "personel" if g in staff else st.get((int(f), g), ("diger", None))[0]]
                    for g, x, y in positions.get(int(f), [])],
        })

    act_sec = {}
    if act is not None:
        a = act[act.table.notna() & act.activity.notna() & (act.activity != "")].drop_duplicates(["frame", "table"])
        for t, g in a.groupby("table"):
            act_sec[int(t)] = (g.activity.value_counts() / config.FPS).round(1).to_dict()
    tables = []
    for t in all_tables:
        r = tables_csv[tables_csv.masa == t]
        r = r.iloc[0] if len(r) else None
        tables.append({"id": t,
                       "occ_ratio": float(r.dolu_orani) if r is not None else 0.0,
                       "occ_sec": float(r.dolu_sn) if r is not None else 0.0,
                       "unique": int(r.farkli_kisi) if r is not None else 0,
                       "max_people": int(r.en_cok_kisi) if r is not None else 0,
                       "avg_sit": None if r is None or pd.isna(r.ort_oturma_sn) else float(r.ort_oturma_sn),
                       "activity": act_sec.get(t, {})})

    people = []
    for g, rows in known.groupby("global_id"):
        cams_seen = {str(int(c)): segments(r.time_sec) for c, r in rows.groupby("camera")}
        visible = segments(rows.time_sec.unique())
        people.append({
            "id": int(g), "staff": int(g) in staff,
            "first": round(float(rows.time_sec.min()), 1), "last": round(float(rows.time_sec.max()), 1),
            "visible": round(sum(e - s for s, e in visible), 1), "cams": cams_seen,
            "seated": [[int(r.masa), r.baslangic_sn, r.bitis_sn] for r in sittings[sittings.global_id == g].itertuples()],
            "queue": [[r.baslangic_sn, r.bitis_sn] for r in waits[waits.global_id == g].itertuples()],
            "thumbs": person_thumbs(out, seq, rows, sizes[int(rows.camera.iloc[0])]),
        })
    people.sort(key=lambda p: p["first"])

    cameras = []
    for c in cams:
        g = guests[guests.camera == c]
        per_frame = g.groupby("frame").global_id.nunique().reindex(frames, fill_value=0)
        cameras.append({"cam": c, "people_seen": int(g.global_id.nunique()), "avg_people": round(float(per_frame.mean()), 2),
                        "max_people": int(per_frame.max()), "img": f"cams/cam{c:02d}.jpg",
                        "roi": f"cams/cam{c:02d}_roi.jpg"})

    guest_people = [p for p in people if not p["staff"]]
    n_tables = max(len(all_tables), 1)
    occ_counts = [len(x["occ"]) for x in timeline]
    kpi = {
        "peak_occupancy": round(100 * max(occ_counts, default=0) / n_tables),
        "tables_used_peak": [max(occ_counts, default=0), len(all_tables)],
        "unique_people": len(guest_people),
        "cross_camera": sum(len(p["cams"]) > 1 for p in guest_people),
        "avg_occupancy": round(100 * float(np.mean(occ_counts)) / n_tables) if occ_counts else 0,
        "avg_cameras": round(float(np.mean([len(p["cams"]) for p in guest_people])), 1) if guest_people else 0,
        "avg_visible": round(float(np.mean([p["visible"] for p in guest_people])), 1) if guest_people else 0,
        "avg_sit": round(float(sittings.sure_sn.mean()), 1) if len(sittings) else None,
        "avg_wait": round(float(waits.sure_sn.mean()), 1) if len(waits) else None,
        "waiting_people": int(waits.global_id.nunique()) if len(waits) else 0,
        "staff": len(staff),
    }

    camera_images(out, info, sizes, int(frames[len(frames) // 2]))
    target = out / "grid.mp4"
    if video is not None:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-t", f"{duration:.2f}", "-c", "copy",
                        "-movflags", "+faststart", str(target)], check=True)
    else:
        source = config.sequence_dir(seq) / "clip_map.csv"
        if not target.exists() or (source.is_file() and target.stat().st_mtime < source.stat().st_mtime):
            clean_grid(seq, cams, times.tolist(), target)
    (out / "boxes.json").write_text(json.dumps(boxes_of(tracks, st, staff, cams, sizes, frames), separators=(",", ":")),
                                    encoding="utf-8")

    venue = clips.venue_of(seq)
    head = {"id": run.name, "kind": "prepared", "started": (run / "run.json").stat().st_mtime, "ended": None, "complete": True,
            **(extra or {}), "clip_id": f"{seq}_" + "_".join(f"cam{c:02d}" for c in cams) + "_demo", "venue": venue,
            "venue_name": clips.venue_name(venue), "clip_name": clips.clip_name(seq), "sequence": seq, "duration": round(duration, 2),
            "cams": cams, "kpi": kpi}
    data = {**head, "groups": groups_of(periods, sittings), "spots": table_spots(seq, cams, sizes),
            "fps": config.FPS, "cameras": cameras, "has_activity": act is not None, "tables": tables,
            "people": people, "timeline": timeline, "plan": geometry,
            "periods": periods.to_dict("records"),
            "sittings": sittings.drop(columns=["kesik"]).to_dict("records"),
            "waits": waits.drop(columns=["kesik"]).to_dict("records"),
            "id_method": info.get("id_method")}
    (out / "data.json").write_text(json.dumps(_clean(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                                   encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(_clean(head), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return data


def _clean(x):
    """İç içe yapıda NaN/inf -> None."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def build_all(runs):
    """Verilen çıktı klasörlerinden dashboard'u baştan kurar (outputs/dashboard)."""
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "clips").iterdir():
        if old.name not in {r.name for r in runs}:
            shutil.rmtree(old, ignore_errors=True)
    for run in runs:
        d = build(run)
        print(f"{run.name}: {len(d['people'])} kişi, {len(d['tables'])} masa, {d['duration']} sn", flush=True)
    print("->", OUT)


def build_one(run):
    """Tek kesitin dashboard verisi; diğer kesitlere dokunmaz (canlı işleme bitince)."""
    OUT.mkdir(parents=True, exist_ok=True)
    return build(run)
