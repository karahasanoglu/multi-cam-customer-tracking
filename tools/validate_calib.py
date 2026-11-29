"""Dört kamera kalibrasyonunun ölçümsüz doğrulaması (adım 5). Eşikler docs/homografi_arastirma.md bölüm 8'den.

V1  Birini dışarıda bırakma: her F/T landmark'ı çıkarılıp kalibrasyon yeniden çözülür; landmark bir kameradan kendi
    düzlemine (z = 0 ya da masa yüksekliği) taşınıp diğer kameralara izdüşürülür. Medyan <= 6, %90 <= 15, en çok
    <= 22 px; görüntü kenarına yakın (r > 0,8) gözlemler ayrıca, <= 30 px.
V2  cam15–cam16 elle kalibrasyonu (BA'ya hiç girmez): zemin çiftleri cam16 -> zemin -> cam15 (kontrol <= 22 px,
    uyum ortalaması <= 15 px); epipolar kontrol çiftlerinde modelin epipolar uzaklığı <= 6 px (düzeltilmiş piksel).
V4  Aynı kişinin aynı karede farklı kameralardaki ayak noktaları krokide: etiketli kişiler
    (tests/data/e_s01_identities.json) ve masada oturmayan ReID izleri (outputs/global_ids/<seq>/tracks.csv).
    Medyan <= 0,30 m, %90 <= 0,60 m. Eski kroki (configs/<seq>_plan.json) aynı ölçüyle yan yana verilir.
V5  Yapısal makullük: kamera yüksekliği 1,8–3,5 m; ayakta duran kişilerin kutudan kestirilen boyu kameralar arasında
    <= %5 farklı.
V8  Bootstrap: landmark'ların %80'iyle 30 kez yeniden çözüm; kamera başına zemin ızgarasında konum sapması.
    Izgara noktalarının sapması medyanı <= 0,3 m.

Çıktı: outputs/calibration/validation.json ve geçti/kaldı tablosu."""
import argparse
import csv
import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import config
from bundle_calib import load_points, solve
from camera_model import load_cameras
from floor_plan import load_plan
from lens import undistort_points


def stats(values):
    v = np.asarray(values, float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3),
            "max": round(float(v.max()), 3)}


def transfer_errors(cams, point, height, size):
    """Bir noktanın her gözleminden diğer kameralara düzlem üzerinden taşınma hatası (px) ve hedefteki r."""
    out = []
    for a, b in combinations(sorted(point["obs"]), 2):
        for src, dst in ((a, b), (b, a)):
            if int(src) not in cams or int(dst) not in cams:
                continue
            xy = cams[int(src)].to_plan(np.float64([point["obs"][src]]), height)[0]
            q = cams[int(dst)].project(np.float64([[xy[0], xy[1], height]]))[0]
            obs = np.float64(point["obs"][dst])
            r = np.linalg.norm(obs - np.asarray(size) / 2) / (np.hypot(*size) / 2)
            out.append((float(np.linalg.norm(q - obs)), float(r)))
    return out


def v1(data, lens_vp, cams, k_start):
    errors, names = [], []
    heights = {}
    for i, p in enumerate(data["points"]):
        if p["type"] not in "FT" or len(p["obs"]) < 2 or p.get("hint") or p.get("source") == "people":
            continue
        rest = dict(data, points=data["points"][:i] + data["points"][i + 1:])
        try:
            problem, x, _ = solve(rest, lens_vp, k_starts=(k_start,), verbose=False)
        except ValueError:
            continue
        solved = problem.cameras(x)
        height = 0.0 if p["type"] == "F" else float(x[problem.table_index[p["group"]]]) \
            if p["group"] in problem.table_index else None
        if height is None:
            continue
        heights[p["name"]] = height
        for e, r in transfer_errors(solved, p, height, problem.size):
            errors.append((e, r)); names.append(p["name"])
    e = np.array([x[0] for x in errors]) if errors else np.zeros(0)
    r = np.array([x[1] for x in errors]) if errors else np.zeros(0)
    inner, outer = stats(e[r <= .8]), stats(e[r > .8])
    ok = inner.get("n", 0) > 0 and inner["median"] <= 6 and inner["p90"] <= 15 and inner["max"] <= 22 \
        and (outer["n"] == 0 or outer["max"] <= 30)
    worst = sorted(zip(e, names), reverse=True)[:8]
    return {"inner": inner, "edge": outer, "worst": [[n, round(float(v), 1)] for v, n in worst], "pass": bool(ok)}


def fundamental(a, b):
    """u_b^T F u_a = 0 in corrected pixels of cameras a and b."""
    R = b.R @ a.R.T
    t = b.R @ (a.C - b.C)
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    return np.linalg.inv(b.K).T @ E @ np.linalg.inv(a.K)


def v2(cams, seq):
    ground = json.loads((config.ROOT / "configs" / f"{seq}_cam15_cam16.json").read_text(encoding="utf-8"))
    res = {}
    for key in ("fit", "check"):
        err = []
        for p15, p16 in ground[key]:
            xy = cams[16].to_plan(np.float64([p16]))[0]
            err.append(float(np.linalg.norm(cams[15].project(np.float64([[*xy, 0]]))[0] - p15)))
        res[f"ground_{key}"] = [round(v, 1) for v in err]
    epi = json.loads((config.ROOT / "configs" / f"{seq}_cam15_cam16_epipolar.json").read_text(encoding="utf-8"))
    a, b = cams[15], cams[16]
    F = fundamental(a, b)
    dist = []
    for p15, p16 in epi["check"]:
        u = np.append(undistort_points(np.float64([p15]), a.k, a.size)[0], 1)
        v = np.append(undistort_points(np.float64([p16]), b.k, b.size)[0], 1)
        l2, l1 = F @ u, F.T @ v
        dist.append(max(abs(v @ l2) / np.linalg.norm(l2[:2]), abs(u @ l1) / np.linalg.norm(l1[:2])))
    res["epipolar_check"] = [round(float(v), 1) for v in dist]
    res["pass"] = bool(max(res["ground_check"]) <= 22 and np.mean(res["ground_fit"]) <= 15 and max(dist) <= 6)
    return res


def people_rows(seq, cams_sizes):
    """(kare, global id) -> {kamera: (ayak, baş)} masada oturmayan ve kutusu alt kenara değmeyen ReID satırlarından."""
    path = config.OUT_DIR / "global_ids" / seq / "tracks.csv"
    cache = config.OUT_DIR / "global_ids" / f"{seq}_13_14_15_16_cache.pkl"
    if not path.exists() or not cache.exists():
        return {}
    tracks = pickle.load(open(cache, "rb"))[1]
    seated = {}
    for key, rec in tracks.items():
        seated[key] = {f for f, t in zip(rec["frames"], rec["tables"]) if t is not None}
    groups = {}
    for r in csv.DictReader(open(path)):
        if not r["global_id"]:
            continue
        frame, cam, lid = int(r["frame"]), int(r["camera"]), int(r["local_id"])
        x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        if frame in seated.get((cam, lid), ()) or y2 >= cams_sizes[cam][1] - 3 or y1 <= 3:
            continue
        groups.setdefault((frame, r["global_id"]), {})[cam] = (((x1 + x2) / 2, y2), ((x1 + x2) / 2, y1))
    return {k: v for k, v in groups.items() if len(v) > 1}


def plan_distances(groups, to_plan):
    out = []
    for cams in groups.values():
        pos = {c: to_plan(c, foot) for c, (foot, _) in cams.items()}
        out += [float(np.linalg.norm(pos[a] - pos[b])) for a, b in combinations(sorted(pos), 2)]
    return out


def v4(cams, seq):
    sizes = {c: cam.size for c, cam in cams.items()}
    new = lambda c, p: cams[c].to_plan(np.float64([p]))[0]
    old_path = config.ROOT / "configs" / f"{seq}_plan.json"
    old_plan = load_plan(old_path, {c: list(s) for c, s in sizes.items()}) if old_path.exists() else {}
    old = lambda c, p: old_plan[c].to_plan(np.float64([p]))[0]
    labels = json.loads((config.ROOT / "tests" / "data" / "e_s01_identities.json").read_text(encoding="utf-8"))
    labelled = {}
    for name, refs in labels["people"].items():
        for cam, frame, x1, y1, x2, y2 in refs:
            if cam in cams:
                labelled.setdefault((frame, name), {})[cam] = (((x1 + x2) / 2, y2), ((x1 + x2) / 2, y1))
    labelled = {k: v for k, v in labelled.items() if len(v) > 1}
    reid = people_rows(seq, sizes)
    res = {"labelled_new": stats(plan_distances(labelled, new)), "reid_new": stats(plan_distances(reid, new))}
    if old_plan:
        res["labelled_old_plan"] = stats(plan_distances(labelled, old))
        res["reid_old_plan"] = stats(plan_distances(reid, old))
    r = res["reid_new"]
    res["pass"] = bool(r.get("n", 0) > 0 and r["median"] <= .30 and r["p90"] <= .60)
    return res, reid


def person_height(cam, foot, head):
    """Ayak krokide P ise baş ışınının P'deki dikey doğruya en yakın noktasının yüksekliği."""
    P = cam.to_plan(np.float64([foot]))[0]
    u = undistort_points(np.float64([head]), cam.k, cam.size)[0]
    d = cam.R.T @ np.linalg.inv(cam.K) @ np.array([u[0], u[1], 1.0])
    # C + s d ile (P, z) dikey doğrusu arasında en yakın nokta: yataydaki uzaklığı en küçükleyen s.
    h = d[:2]
    s = (P - cam.C[:2]) @ h / (h @ h)
    return float(cam.C[2] + s * d[2])


def v5(cams, reid):
    heights = {c: [] for c in cams}
    for group in reid.values():
        for c, (foot, head) in group.items():
            heights[c].append(person_height(cams[c], foot, head))
    med = {c: round(float(np.median(v)), 3) for c, v in heights.items() if v}
    spread = (max(med.values()) / min(med.values()) - 1) if len(med) > 1 else 0.0
    cam_h = {c: round(float(cam.C[2]), 2) for c, cam in cams.items()}
    ok = all(1.8 <= h <= 3.5 for h in cam_h.values()) and len(med) > 1 and spread <= .05
    return {"camera_height_m": cam_h, "person_height_median_m": med,
            "person_samples": {c: len(v) for c, v in heights.items()}, "person_height_spread": round(spread, 3),
            "pass": bool(ok)}


def v8(data, lens_vp, cams, k_start, runs, rng):
    xy = np.array([[x, y] for x in np.arange(-3, 9.01, .5) for y in np.arange(-3, 9.01, .5)])
    samples = {c: [] for c in cams}
    pixels = {}
    for c, cam in cams.items():
        X = np.column_stack([xy, np.zeros(len(xy))])
        q = cam.project(X)
        ok = (cam.depth(X) > .5) & (q[:, 0] > 30) & (q[:, 0] < cam.size[0] - 30) & (q[:, 1] > 30) & (q[:, 1] < cam.size[1] - 30)
        pixels[c] = q[ok]
    for _ in range(runs):
        keep = rng.random(len(data["points"])) < .8
        sub = dict(data, points=[p for p, k in zip(data["points"], keep) if k])
        try:
            problem, x, _ = solve(sub, lens_vp, k_starts=(k_start,), verbose=False)
        except ValueError:
            continue
        solved = problem.cameras(x)
        # Her çözümün dünya çerçevesi biraz farklı olabilir: referans çözüme benzerlik dönüşümüyle hizalanır.
        ref = np.vstack([cams[c].to_plan(pixels[c]) for c in cams])
        est = np.vstack([solved[c].to_plan(pixels[c]) for c in cams])
        a, b = est - est.mean(0), ref - ref.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        Rot = u @ vt
        start = 0
        for c in cams:
            n = len(pixels[c])
            samples[c].append((est[start:start + n] - est.mean(0)) @ Rot + ref.mean(0))
            start += n
    res = {}
    for c, runs_c in samples.items():
        if len(runs_c) < 3:
            continue
        sd = np.linalg.norm(np.std(np.stack(runs_c), axis=0), axis=1)
        res[str(c)] = {"median_sd_m": round(float(np.median(sd)), 3), "share_below_0_3": round(float(np.mean(sd <= .3)), 2)}
    res["pass"] = bool(res and all(v["median_sd_m"] <= .3 for k, v in res.items() if k != "pass"))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--bootstrap", type=int, default=30)
    p.add_argument("--skip", nargs="*", default=[], help="atlanacak testler, örn. V1 V8")
    a = p.parse_args()
    data = load_points(a.seq)
    lens_vp = json.loads((config.ROOT / "configs" / f"{a.seq}_lens_vp.json").read_text(encoding="utf-8"))
    cams = load_cameras(config.ROOT / "configs" / f"{a.seq}_cameras.json")
    k_start = float(next(iter(cams.values())).k)
    result = {}
    if "V1" not in a.skip:
        result["V1"] = v1(data, lens_vp, cams, k_start)
    if "V2" not in a.skip and 15 in cams and 16 in cams:
        result["V2"] = v2(cams, a.seq)
    reid = {}
    if "V4" not in a.skip:
        result["V4"], reid = v4(cams, a.seq)
    if "V5" not in a.skip:
        result["V5"] = v5(cams, reid or people_rows(a.seq, {c: cam.size for c, cam in cams.items()}))
    if "V8" not in a.skip:
        result["V8"] = v8(data, lens_vp, cams, k_start, a.bootstrap, np.random.default_rng(0))
    out = config.OUT_DIR / "calibration" / "validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, r in result.items():
        print(f"{name}: {'GEÇTİ' if r['pass'] else 'KALDI'}  " + json.dumps({k: v for k, v in r.items() if k != "pass"},
                                                                        ensure_ascii=False))
    print(out)


if __name__ == "__main__":
    main()
