"""Kat planı geometrisi (zemin düzlemi, metre): masa çokgenleri, kasa, kuyruk alanı ve kameralar. Kalibre kamera
modelleriyle çizilmiş bölgelerden izdüşürülür; her bölge için en yakından (görüntüde en büyük) gören kamera kullanılır."""
import cv2
import numpy as np

from cafe import config
from cafe.multicam.camera_model import TABLE_TOP_M, load_sequence_rig
from cafe.tracking import zones

COUNTER_TOP_M = .95   # kasa bölgesi tezgâhın üstüne çizilir
MAX_AREA_M2 = 25.0    # ufka yakın, izdüşümü bozulan çokgenler atlanır


def _project(camera, poly, z):
    p = camera.to_plan(np.asarray(poly, float), z)
    if not np.isfinite(p).all() or cv2.contourArea(p.astype(np.float32)) > MAX_AREA_M2:
        return None
    return p


def _largest(views):
    """[(piksel alanı, plan çokgeni)] içinden en büyük piksel alanlısı."""
    views = [v for v in views if v[1] is not None]
    return max(views, key=lambda v: v[0])[1] if views else None


def geometry(seq, cams, sizes):
    """{"tables": {ortak masa: [[x, y], ...]}, "counter": [...], "queue": [...], "cameras": {kamera: {"pos", "dir"}},
    "bounds": [x0, y0, x1, y1]}; kalibrasyon yoksa None."""
    try:
        rig = load_sequence_rig(config.seq_config(seq, "cameras"), config.seq_config(seq, "tables"), seq, cams, sizes)
    except (OSError, ValueError, KeyError):
        return None
    tables, counter, queue = {}, [], []
    for c in cams:
        path = config.zones_path(seq, c)
        area = zones.load(path if path.is_file() else None, sizes[c])
        cam = rig.cameras[c]
        for t, poly in area.get("table", {}).items():
            shared = rig.tables[c].get(t)
            if shared is not None:
                tables.setdefault(shared, []).append((cv2.contourArea(poly), _project(cam, poly, TABLE_TOP_M)))
        for kind, z, out in (("counter", COUNTER_TOP_M, counter), ("queue", 0.0, queue)):
            polys = area.get(kind, [])
            if polys:
                out.append((sum(cv2.contourArea(p) for p in polys), [_project(cam, p, z) for p in polys]))
    tables = {t: _largest(v) for t, v in tables.items()}
    tables = {t: p for t, p in tables.items() if p is not None}
    if not tables:
        return None
    # kasa ve kuyruk alanı: kameraların izdüşümlerinden zeminde en küçüğü (uzaktan, ufka yakın görüşte çokgen şişer)
    def smallest(views):
        views = [[p for p in polys if p is not None] for _, polys in views]
        return min((v for v in views if v), key=lambda v: sum(cv2.contourArea(p.astype(np.float32)) for p in v),
                   default=[])
    counter, queue = smallest(counter), smallest(queue)
    # plan sınırı: masalar, kuyruk ve kameralar (mekânın köşelerindeler); kasa sınıra kırpılır
    pts = np.vstack(list(tables.values()) + queue + [np.asarray(rig.cameras[c].C, float)[None, :2] for c in cams])
    lo, hi = pts.min(0) - .6, pts.max(0) + .6
    counter = [np.clip(p, lo, hi) for p in counter]
    counter = [p for p in counter if cv2.contourArea(p.astype(np.float32)) > .05]
    cameras = {}
    for c in cams:
        m = rig.cameras[c]
        axis = np.asarray(m.R, float)[2][:2]
        pos = np.asarray(m.C, float)[:2]
        cameras[c] = {"pos": pos.round(3).tolist(), "dir": round(float(np.degrees(np.arctan2(axis[1], axis[0]))), 1)}
    r = lambda p: np.asarray(p).round(3).tolist()  # noqa: E731
    return {"tables": {int(t): r(p) for t, p in sorted(tables.items())}, "counter": [r(p) for p in counter],
            "queue": [r(p) for p in queue], "cameras": cameras, "bounds": [*lo.round(3).tolist(), *hi.round(3).tolist()]}


def smooth_tracks(frames, gids, xy, half=4, max_step=1.2):
    """Kişi başına konum yumuşatma: kare başına ardışık sıçrama max_step metreden büyükse (yanlış izdüşüm) atlanır,
    sonra ortalı medyan ve ortalama (±half kare). frames, gids: (n,), xy: (n, 2). Dönüş: (n, 2)."""
    import pandas as pd
    d = pd.DataFrame({"f": frames, "g": gids, "x": xy[:, 0], "y": xy[:, 1]})
    out = np.full_like(xy, np.nan, dtype=float)
    for _, g in d.sort_values("f").groupby("g"):
        p = g[["x", "y"]].to_numpy(float)
        keep = np.ones(len(p), bool)
        last, rejected = None, 0
        for i, q in enumerate(p):
            # bir sonraki kareye en çok max_step / 2 m; üst üste 3 ret olursa kişi gerçekten oradadır, yeni dayanak
            if (last is not None and rejected < 3
                    and np.linalg.norm(q - p[last]) > max_step * max(1, g.f.iloc[i] - g.f.iloc[last]) / 2):
                keep[i] = False
                rejected += 1
                continue
            last, rejected = i, 0
        s = pd.DataFrame(np.where(keep[:, None], p, np.nan), index=g.f.to_numpy())
        s = s.interpolate(limit_area="inside").rolling(2 * half + 1, center=True, min_periods=1).median()
        s = s.rolling(2 * half + 1, center=True, min_periods=1).mean()
        out[g.index.to_numpy()] = s.to_numpy()
    return out
