"""Ortak kimliklerin etiketsiz öz-tutarlılık denetimi (GT gerekmez).

Kameralar arası kimlik GT'si yalnız birkaç kesitte var; geri kalanında (D_r, D_k, yeni videolar) kimlik hatası ancak
çıktının kendi içindeki tutarsızlıklarından görülebilir. Bir kesitin kimlikleri (tracks.csv satırları + global kimlik)
ve çevrimdışı kipin kanıtı (tracklet_ids.Evidence: kameralar arası 3B uyum, üçgenlenen konum, gözlem kayıtları, temiz
ReID) üzerinden:

- duplicate_boxes      aynı kamera ve karede aynı kimliği taşıyan fazla kutu (olanaksız; 0 olmalı)
- xcam_contradiction   aynı kimliğin farklı kameralardaki eş zamanlı görüntülerinden 3B çelişenlerin payı (kenara
                       değen kutular hariç)
- speed_jumps          kimliğin üçgenlenen zemin konumunun ardışık iki gözlem arasında > SPEED m/s (+ SLACK m) sıçraması
                       (gizli kimlik değişimi)
- bimodal_ids          temiz ReID vektörleri iki belirgin öbek oluşturan kimlikler (iki kişinin birleşmesi)
- ghost_links          GHOST_GAP saniyeden kısa arayla biten ve başlayan, zeminde yakın ve görünüşü benzer iki ayrı
                       kimlik (eksik birleştirme; sahne kesmeleri hariç)
- spatial_breaks       BREAK_GAP saniye içinde aynı yerde biten ve başlayan iki kimlik (görünüşe bakmadan; sahne
                       kesmeleri hariç)
- interior_births/deaths  kesitin başı / sonu (ve sahne kesmeleri) dışında doğan ya da biten kimlikler
- flicker_ids          toplam FLICKER saniyeden kısa görülen kimlikler
- orphans              en az üç kameranın gördüğü bölgede ORPHAN saniyeden uzun yalnızca tek kamerada kalan kimlikler
                       (kaçırılan kameralar arası birleştirme; oturanlar dahil)
- pair_error           kamera çifti başına, aynı kimliğin iki görüntüsünün üçgenleme hatası (kutu boyu cinsinden medyan
                       ve p90; kalibrasyonun göstergesi)
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from cafe import config
from cafe.multicam.geometry import cosine_two_means, unit_vector
from cafe.multicam.tracklet_ids import ObsCol, RowCol

SPEED, SLACK = 4.5, .5
GHOST_GAP, GHOST_DIST, GHOST_COS = 3.0, .8, .75
BREAK_GAP, BREAK_DIST = 15.0, .8
EDGE_SEC = 2.0
FLICKER = 2.0
ORPHAN = 5.0
BIMODAL_COS, BIMODAL_SHARE, BIMODAL_MIN = .45, .2, 20
HEAD_Z = 1.0   # görünürlük denetiminde izdüşürülen nokta yüksekliği (m)


def _gid_lookup(rows, gid):
    """{(kamera, yerel id, kare): kimlik}."""
    return dict(zip(zip(rows.camera.astype(int), rows.local_id.astype(int), rows.frame.astype(int)),
                    np.asarray(gid, int)))


def positions(rows, gid, evidence):
    """Kare ve kimlik başına zemin konumu: DataFrame (frame, gid, x, y, triangulated). Aynı kimliğin iki kameradaki
    uyumlu görüntülerinin üçgenlenen konumlarının medyanı; yoksa tek görüş ayak konumları, o da yoksa tek görüş omuz
    (oturanlar dahil) konumlarının medyanı."""
    lookup = _gid_lookup(rows, gid)
    tri = defaultdict(list)
    r = evidence.all_rows()
    cols = [RowCol.FRAME, RowCol.CAM_A, RowCol.LOCAL_A, RowCol.CAM_B, RowCol.LOCAL_B,
            RowCol.RESULT, RowCol.X, RowCol.Y]
    for f, ca, la, cb, lb, res, x, y in r[:, cols]:
        if res <= 0 or not np.isfinite(x):
            continue
        ga, gb = lookup.get((int(ca), int(la), int(f))), lookup.get((int(cb), int(lb), int(f)))
        if ga is not None and ga == gb:
            tri[(int(f), ga)].append((x, y))
    single_feet = defaultdict(list)
    single_shoulder = defaultdict(list)
    obs, _, _ = evidence.observations()
    for o in obs:
        g = lookup.get((int(o[ObsCol.CAM]), int(o[ObsCol.LOCAL]), int(o[ObsCol.FRAME])))
        if g is None or not np.isfinite(o[ObsCol.FX]):
            continue
        target = single_feet if o[ObsCol.FEET] > 0 else single_shoulder
        target[(int(o[ObsCol.FRAME]), g)].append((o[ObsCol.FX], o[ObsCol.FY]))
    out = []
    for key in set(tri) | set(single_feet) | set(single_shoulder):
        if key in tri:
            pts, is_tri = tri[key], True
        elif key in single_feet:
            pts, is_tri = single_feet[key], False
        else:
            pts, is_tri = single_shoulder[key], False
        x, y = np.median(np.asarray(pts), axis=0)
        out.append((*key, x, y, is_tri))
    df = pd.DataFrame(out, columns=["frame", "gid", "x", "y", "triangulated"])
    df = df.astype(dict(frame=int, gid=int, x=float, y=float, triangulated=bool))
    return df.sort_values(["gid", "frame"])


def _visible_cams(evidence, xy, z=HEAD_Z):
    return evidence.visible_cameras(xy, z)


def _empty_result():
    return dict(
        duplicate_boxes=0, ids=0, xcam_contradiction=0.0, pair_error={},
        speed_jumps=0, bimodal_ids=0, interior_births=0, interior_deaths=0,
        flicker_ids=0, ghost_links=0, spatial_breaks=0, orphans=0,
    )


def compute(rows, gid, evidence, times=None, scene_cuts=()):
    """rows: DataFrame (frame, camera, local_id); gid: satır başına global kimlik; times: {kare: saniye} (yoksa kare /
    FPS). Dönüş: metrikler sözlüğü."""
    gid = np.asarray(gid, int)
    known = gid != 0   # tracklet_ids.NO_ID: kimliksiz kutu
    rows, gid = rows[known], gid[known]
    if len(rows) == 0:
        return _empty_result()
    frames = rows.frame.astype(int).to_numpy()
    if times is None:
        times = {f: (f - 1) / config.FPS for f in np.unique(frames)}
    t = np.array([times[f] for f in frames])
    start, end = float(t.min()), float(t.max())
    out = {}

    df = pd.DataFrame(dict(frame=frames, camera=rows.camera.astype(int).to_numpy(), gid=gid, t=t))
    dup = df.groupby(["frame", "camera", "gid"]).size()
    out["duplicate_boxes"] = int((dup - 1).clip(lower=0).sum())
    out["ids"] = int(len(np.unique(gid)))

    lookup = _gid_lookup(rows, gid)
    r = evidence.all_rows()
    same, contra, pair_err = 0, 0, defaultdict(list)
    for f, ca, la, cb, lb, res, w, border, err in r[:, :RowCol.X]:
        ga, gb = lookup.get((int(ca), int(la), int(f))), lookup.get((int(cb), int(lb), int(f)))
        if ga is None or ga != gb or res == 0:
            continue
        if border and res < 0:
            continue
        same += 1
        contra += res < 0
        if np.isfinite(err):
            pair_err[(int(min(ca, cb)), int(max(ca, cb)))].append(err)
    out["xcam_contradiction"] = round(contra / max(same, 1), 4)
    out["pair_error"] = {f"{a}-{b}": dict(median=round(float(np.median(v)), 4), p90=round(float(np.percentile(v, 90)), 4),
                                          n=len(v)) for (a, b), v in sorted(pair_err.items())}

    pos = positions(rows, gid, evidence)
    pos["t"] = pos.frame.map(times)
    jumps = 0
    for g, p in pos.loc[pos.triangulated.to_numpy(bool)].groupby("gid"):
        xy, tt = p[["x", "y"]].to_numpy(), p.t.to_numpy()
        dt = np.diff(tt)
        d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        ok = (dt > 0) & (dt <= 1.0)
        jumps += int(((d > SPEED * dt + SLACK) & ok).sum())
    out["speed_jumps"] = jumps

    # Temiz ReID ortalamaları ve öbekleşme
    clean = defaultdict(list)
    for (c, l), items in evidence.clean.items():
        for f, e in items:
            g = lookup.get((int(c), int(l), int(f)))
            if g is not None:
                clean[g].append(np.asarray(e, np.float32))
    means, bimodal = {}, 0
    for g, v in clean.items():
        X = np.stack([unit_vector(e) for e in v])
        means[g] = unit_vector(X.mean(0))
        if len(X) >= BIMODAL_MIN:
            lab, a, b = cosine_two_means(X, iters=10, min_cluster=1)
            if lab is not None:
                share = min(float(lab.mean()), 1.0 - float(lab.mean()))
                bimodal += int(share >= BIMODAL_SHARE and float(a @ b) < BIMODAL_COS)
    out["bimodal_ids"] = int(bimodal)

    # Doğum / ölüm, hayalet bağ, mekânsal kopukluk (sahne kesmeleri hariç)
    span = df.groupby("gid").t.agg(["min", "max"])
    cuts = sorted(times[f] for f in scene_cuts if f in times)
    near_edge = lambda s: s - start <= EDGE_SEC or end - s <= EDGE_SEC or any(abs(s - c) <= EDGE_SEC for c in cuts)
    out["interior_births"] = int(sum(not near_edge(s) for s in span["min"]))
    out["interior_deaths"] = int(sum(not near_edge(e) for e in span["max"]))
    out["flicker_ids"] = int(((span["max"] - span["min"]) < FLICKER).sum())
    first = {g: p.iloc[0] for g, p in pos.groupby("gid")}
    last = {g: p.iloc[-1] for g, p in pos.groupby("gid")}
    ghosts, breaks = 0, 0
    for a, la in last.items():
        for b, fb in first.items():
            if a == b:
                continue
            gap = fb.t - la.t
            if not 0 < gap <= BREAK_GAP:
                continue
            if any(la.t < c <= fb.t for c in cuts):
                continue
            d = np.hypot(fb.x - la.x, fb.y - la.y)
            breaks += d < BREAK_DIST
            if gap <= GHOST_GAP and d < GHOST_DIST and a in means and b in means and float(means[a] @ means[b]) > GHOST_COS:
                ghosts += 1
    out["ghost_links"] = int(ghosts)
    out["spatial_breaks"] = int(breaks)

    # Yalnız tek kamerada kalan kimlikler (kesitin başka yerlerinde çok kameralı izlenenler hariç)
    per = df.groupby(["gid", "frame"]).camera.nunique().reset_index()
    total_cams = df.groupby("gid").camera.nunique()
    single_cam_ids = set(total_cams[total_cams == 1].index)
    dt = float(np.median(np.diff(sorted(times.values())))) if len(times) > 1 else 1 / config.FPS
    pos_idx = pos.set_index(["gid", "frame"])
    orphans = 0
    for g, p in per[per.gid.isin(single_cam_ids)].groupby("gid"):
        keys = [(g, f) for f in p.frame if (g, f) in pos_idx.index]
        inside = sum(_visible_cams(evidence, pos_idx.loc[k, ["x", "y"]].to_numpy(float)) >= 3 for k in keys[::5]) * 5
        orphans += inside * dt > ORPHAN
    out["orphans"] = int(orphans)
    return out


SUMMARY = ("ids", "duplicate_boxes", "xcam_contradiction", "speed_jumps", "bimodal_ids", "ghost_links",
           "spatial_breaks", "interior_births", "interior_deaths", "flicker_ids", "orphans")
