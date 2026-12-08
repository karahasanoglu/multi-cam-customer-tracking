"""pose_5fps'teki her (track, kare) satırı için özellik vektörü ve geçerlilik maskesi üretir.

Noktalar omuz ortasına göre hizalanır, kutu yüksekliğiyle ölçeklenir; kol/baş ölçüleri omuz genişliğiyle ölçeklenir.
Zamansal özellikler aynı track'in ±HALF karesi üzerindendir. Eşleşmeyen satırda her şey maskelidir. Bacak (diz, ayak
bileği) özellikleri oturma/ayakta ayrımı içindir; masa arkasında görünmediklerinde maskelidir.

    python action_recognition/features/features.py [--extra]
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KPT_THR = 0.4
DT = 6 / 29.97
HALF = 12
POINTS = ["head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip"]
HEAD, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP = range(9)
NOSE, LEYE = 0, 1
NAMES = [f"{p}_{a}" for p in POINTS for a in ("x", "y", "c")] + [
    "aspect", "torso_ratio", "head_pos", "hip_pos", "height_rel", "neck_tilt",
    "l_elbow_angle", "r_elbow_angle", "l_wrist_above_shoulder", "r_wrist_above_shoulder",
    "body_speed", "box_speed", "l_wrist_speed", "r_wrist_speed", "l_wrist_head_dist", "r_wrist_head_dist",
    "nearest_dist", "interaction",
    "head_pitch", "l_arm_ext", "r_arm_ext", "wrists_dist", "l_wrist_hip", "r_wrist_hip", "hand_mouth",
    "nearest_motion",
    "hm_min", "hm_events", "wrist_range", "raised_frac", "raised_still", "wrist_jerk", "body_jerk", "head_down_mean",
]
LEG_POINTS = ["l_knee", "r_knee", "l_ankle", "r_ankle"]
LKNEE, RKNEE, LANK, RANK = 13, 14, 15, 16
NAMES += [f"{p}_{a}" for p in LEG_POINTS for a in ("x", "y", "c")] + [
    "l_knee_angle", "r_knee_angle", "l_thigh_drop", "r_thigh_drop", "ankle_below_hip", "knee_below_hip"]


def mid(p, v, a, b, fallback):
    both = (v[:, a] & v[:, b])[:, None]
    out = np.where(both, (p[:, a] + p[:, b]) / 2, np.where(v[:, a][:, None], p[:, a], p[:, b]))
    ok = v[:, a] | v[:, b]
    return np.where(ok[:, None], out, fallback), ok


def angle(p, v, a, b, c):
    u, w = p[:, a] - p[:, b], p[:, c] - p[:, b]
    cos = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-6)
    return np.arccos(np.clip(cos, -1, 1)) / np.pi, v[:, a] & v[:, b] & v[:, c]


def previous_rows(track, frame):
    order = np.lexsort((frame, track))
    prev = np.full(len(track), -1)
    same = (track[order][1:] == track[order][:-1]) & (frame[order][1:] - frame[order][:-1] == 6)
    prev[order[1:][same]] = order[:-1][same]
    return prev


def clip_features(d):
    n = len(d["track"])
    kp, matched, track, frame = d["kpts"], d["matched"], d["track"], d["frame"]
    box = d["det_box"]
    h = np.maximum(box[:, 3] - box[:, 1], 1)
    w = box[:, 2] - box[:, 0]
    conf = kp[:, :, 2] * matched[:, None]
    valid = conf >= KPT_THR

    hv = valid[:, :5]
    head = (kp[:, :5, :2] * hv[..., None]).sum(1) / np.maximum(hv.sum(1), 1)[:, None]
    p = np.concatenate([head[:, None], kp[:, 5:13, :2]], 1)
    c = np.concatenate([conf[:, :5].max(1, keepdims=True), conf[:, 5:13]], 1)
    v = np.concatenate([hv.any(1, keepdims=True), valid[:, 5:13]], 1)

    top = np.stack([(box[:, 0] + box[:, 2]) / 2, box[:, 1] + 0.2 * h], 1)
    origin, origin_ok = mid(p, v, LSH, RSH, top)
    hip, hip_ok = mid(p, v, LHIP, RHIP, top)
    rel = (p - origin[:, None]) / h[:, None, None]
    rel[~v] = 0

    X, M = {}, {}
    for i, name in enumerate(POINTS):
        X[f"{name}_x"], X[f"{name}_y"], X[f"{name}_c"] = rel[:, i, 0], rel[:, i, 1], c[:, i]
        M[f"{name}_x"] = M[f"{name}_y"] = v[:, i]
        M[f"{name}_c"] = matched

    X["aspect"], M["aspect"] = w / h, matched
    X["torso_ratio"], M["torso_ratio"] = (hip[:, 1] - origin[:, 1]) / h, origin_ok & hip_ok
    X["head_pos"], M["head_pos"] = (p[:, HEAD, 1] - box[:, 1]) / h, v[:, HEAD]
    X["hip_pos"], M["hip_pos"] = (hip[:, 1] - box[:, 1]) / h, hip_ok
    hmax = np.zeros(n)
    for t in np.unique(track):
        s = (track == t) & matched
        hmax[track == t] = h[s].max() if s.any() else 1
    X["height_rel"], M["height_rel"] = h / hmax, matched
    neck = p[:, HEAD] - origin
    X["neck_tilt"], M["neck_tilt"] = np.arctan2(neck[:, 0], -neck[:, 1]) / np.pi, v[:, HEAD] & origin_ok
    X["l_elbow_angle"], M["l_elbow_angle"] = angle(p, v, LSH, LEL, LWR)
    X["r_elbow_angle"], M["r_elbow_angle"] = angle(p, v, RSH, REL, RWR)
    for side, sh, wr in (("l", LSH, LWR), ("r", RSH, RWR)):
        X[f"{side}_wrist_above_shoulder"] = (p[:, sh, 1] - p[:, wr, 1]) / h
        M[f"{side}_wrist_above_shoulder"] = v[:, sh] & v[:, wr]

    prev = previous_rows(track, frame)
    has = prev >= 0
    pp = np.where(has, prev, 0)
    center = np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)
    speed = lambda a, b: np.linalg.norm(a - b, axis=1) / h / DT
    X["body_speed"], M["body_speed"] = speed(origin, origin[pp]), has & origin_ok & origin_ok[pp]
    X["box_speed"], M["box_speed"] = speed(center, center[pp]), has & matched & matched[pp]
    for side, wr in (("l", LWR), ("r", RWR)):
        X[f"{side}_wrist_speed"] = speed(p[:, wr], p[pp, wr])
        M[f"{side}_wrist_speed"] = has & v[:, wr] & v[pp, wr]
        X[f"{side}_wrist_head_dist"] = np.linalg.norm(p[:, wr] - p[:, HEAD], axis=1) / h
        M[f"{side}_wrist_head_dist"] = v[:, wr] & v[:, HEAD]

    wrist_speed = np.max([np.where(M[k], X[k], -1) for k in ("l_wrist_speed", "r_wrist_speed")], 0)
    nearest, near_ok = np.zeros(n), np.zeros(n, bool)
    nmot, nmot_ok = np.zeros(n), np.zeros(n, bool)
    for f in np.unique(frame):
        idx = np.where((frame == f) & matched)[0]
        if len(idx) < 2:
            continue
        raw = np.linalg.norm(center[idx, None] - center[None, idx], axis=2)
        np.fill_diagonal(raw, np.inf)
        dist = raw / ((h[idx, None] + h[None, idx]) / 2)
        j = idx[raw.argmin(1)]
        nearest[idx], near_ok[idx] = dist.min(1), True
        nmot[idx], nmot_ok[idx] = np.maximum(wrist_speed[j], 0), wrist_speed[j] >= 0
    X["nearest_dist"], M["nearest_dist"] = nearest, near_ok
    X["interaction"] = np.maximum(wrist_speed, 0) * np.exp(-nearest)
    M["interaction"] = (wrist_speed >= 0) & near_ok
    X["nearest_motion"], M["nearest_motion"] = nmot, nmot_ok

    arm_head(kp, valid, p, v, h, hip, hip_ok, X, M)
    temporal(track, frame, X, M)
    legs(kp, conf, valid, p, v, origin, hip, hip_ok, h, matched, X, M)

    Xa = np.stack([X[k] for k in NAMES], 1).astype(np.float32)
    Ma = np.stack([M[k] for k in NAMES], 1)
    Xa[~Ma] = 0
    return Xa, Ma


def arm_head(kp, valid, p, v, h, hip, hip_ok, X, M):
    sw = np.where(v[:, LSH] & v[:, RSH], np.linalg.norm(p[:, LSH] - p[:, RSH], axis=1), 0.25 * h)
    sw = np.maximum(sw, 0.12 * h)
    nose, nose_ok = kp[:, NOSE, :2], valid[:, NOSE]
    side = valid[:, LEYE:5]
    side_mid = (kp[:, LEYE:5, :2] * side[..., None]).sum(1) / np.maximum(side.sum(1), 1)[:, None]
    X["head_pitch"], M["head_pitch"] = (nose[:, 1] - side_mid[:, 1]) / sw, nose_ok & side.any(1)
    for s, sh, wr in (("l", LSH, LWR), ("r", RSH, RWR)):
        X[f"{s}_arm_ext"] = np.linalg.norm(p[:, wr] - p[:, sh], axis=1) / sw
        M[f"{s}_arm_ext"] = v[:, wr] & v[:, sh]
        X[f"{s}_wrist_hip"] = (hip[:, 1] - p[:, wr, 1]) / sw
        M[f"{s}_wrist_hip"] = v[:, wr] & hip_ok
    X["wrists_dist"], M["wrists_dist"] = np.linalg.norm(p[:, LWR] - p[:, RWR], axis=1) / sw, v[:, LWR] & v[:, RWR]
    mouth = np.where(nose_ok[:, None], nose, p[:, HEAD])
    mouth_ok = nose_ok | v[:, HEAD]
    dl = np.where(v[:, LWR] & mouth_ok, np.linalg.norm(p[:, LWR] - mouth, axis=1) / sw, np.inf)
    dr = np.where(v[:, RWR] & mouth_ok, np.linalg.norm(p[:, RWR] - mouth, axis=1) / sw, np.inf)
    hm = np.minimum(dl, dr)
    X["hand_mouth"], M["hand_mouth"] = np.where(np.isfinite(hm), hm, 0), np.isfinite(hm)


def legs(kp, conf, valid, p, v, origin, hip, hip_ok, h, matched, X, M):
    """Diz ve ayak bileği konumları (omuz ortasına göre, kutu boyuyla ölçekli), diz açısı (kalça-diz-ayak bileği),
    uyluğun dikeyliği (oturanda uyluk yataya yakın) ve ayak bileği/diz ile kalça arasındaki dikey mesafe."""
    lp = kp[:, LKNEE:RANK + 1, :2]
    lv = valid[:, LKNEE:RANK + 1]
    rel = (lp - origin[:, None]) / h[:, None, None]
    rel[~lv] = 0
    for i, name in enumerate(LEG_POINTS):
        X[f"{name}_x"], X[f"{name}_y"], X[f"{name}_c"] = rel[:, i, 0], rel[:, i, 1], conf[:, LKNEE + i]
        M[f"{name}_x"] = M[f"{name}_y"] = lv[:, i]
        M[f"{name}_c"] = matched
    q = np.concatenate([p[:, LHIP:RHIP + 1], lp], 1)  # 0 l_hip, 1 r_hip, 2 l_knee, 3 r_knee, 4 l_ankle, 5 r_ankle
    qv = np.concatenate([v[:, LHIP:RHIP + 1], lv], 1)
    for side, hp, kn, an in (("l", 0, 2, 4), ("r", 1, 3, 5)):
        X[f"{side}_knee_angle"], M[f"{side}_knee_angle"] = angle(q, qv, hp, kn, an)
        thigh = q[:, kn] - q[:, hp]
        X[f"{side}_thigh_drop"] = thigh[:, 1] / (np.linalg.norm(thigh, axis=1) + 1e-6)
        M[f"{side}_thigh_drop"] = qv[:, hp] & qv[:, kn]
    for key, a, b in (("ankle_below_hip", 4, 5), ("knee_below_hip", 2, 3)):
        both = qv[:, a] & qv[:, b]
        y = np.where(both, (q[:, a, 1] + q[:, b, 1]) / 2, np.where(qv[:, a], q[:, a, 1], q[:, b, 1]))
        X[key], M[key] = (y - hip[:, 1]) / h, (qv[:, a] | qv[:, b]) & hip_ok


def temporal(track, frame, X, M):
    for k in ["hm_min", "hm_events", "wrist_range", "raised_frac", "raised_still", "wrist_jerk", "body_jerk",
              "head_down_mean"]:
        X[k], M[k] = np.zeros(len(track)), np.zeros(len(track), bool)
    for t in np.unique(track):
        idx = np.where(track == t)[0]
        idx = idx[np.argsort(frame[idx])]
        pos = (frame[idx] - frame[idx][0]) // 6

        def series(k):
            g = np.full(pos[-1] + 1, np.nan)
            g[pos] = np.where(M[k][idx], X[k][idx], np.nan)
            return g

        hm, hy, pitch, bs = series("hand_mouth"), series("head_y"), series("head_pitch"), series("box_speed")
        ly, ry, lx, rx = series("l_wrist_y"), series("r_wrist_y"), series("l_wrist_x"), series("r_wrist_x")
        for r, q in zip(idx, pos):
            a, b = max(q - HALF, 0), q + HALF + 1
            w_hm = hm[a:b][~np.isnan(hm[a:b])]
            if len(w_hm) >= 5:
                X["hm_min"][r], M["hm_min"][r] = w_hm.min(), True
                far, cnt = False, 0
                for val in w_hm:
                    if not far and val > 1.3:
                        far = True
                    elif far and val < 0.8:
                        cnt, far = cnt + 1, False
                X["hm_events"][r], M["hm_events"][r] = cnt, True
            use_left = (~np.isnan(ly[a:b])).sum() >= (~np.isnan(ry[a:b])).sum()
            wy, wx = (ly[a:b], lx[a:b]) if use_left else (ry[a:b], rx[a:b])
            if (~np.isnan(wy)).sum() >= 8:
                X["wrist_range"][r], M["wrist_range"][r] = np.nanmax(wy) - np.nanmin(wy), True
                d2 = np.abs(np.diff(np.stack([wx, wy], 1), 2, axis=0)).sum(1)
                if (~np.isnan(d2)).sum() >= 3:
                    X["wrist_jerk"][r], M["wrist_jerk"][r] = np.nanmean(d2), True
            wrist_y = np.concatenate([ly[a:b], ry[a:b]])
            head_y = np.concatenate([hy[a:b], hy[a:b]])
            ok = ~np.isnan(wrist_y - head_y)
            if ok.sum() >= 5:
                raised = ok & (wrist_y < head_y)
                X["raised_frac"][r], M["raised_frac"][r] = raised.sum() / ok.sum(), True
                if raised.sum() >= 3:
                    X["raised_still"][r], M["raised_still"][r] = np.std(wrist_y[raised]), True
            db = np.abs(np.diff(bs[a:b]))
            if (~np.isnan(db)).sum() >= 3:
                X["body_jerk"][r], M["body_jerk"][r] = np.nanmean(db), True
            if (~np.isnan(pitch[a:b])).sum() >= 5:
                X["head_down_mean"][r], M["head_down_mean"][r] = np.nanmean(pitch[a:b]), True


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    base = a.data / "extra" if a.extra else a.data
    out = base / "features"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((base / "pose_5fps").glob("*.npz"))[:a.limit]
    for f in files:
        d = np.load(f)
        X, M = clip_features(d)
        np.savez_compressed(out / f.name, X=X, M=M, names=np.array(NAMES),
                            **{k: d[k] for k in ("track", "frame", "cls", "group", "interp", "matched")})
    print(f"{len(files)} dosya, {len(NAMES)} özellik -> {out}")


if __name__ == "__main__":
    main()
