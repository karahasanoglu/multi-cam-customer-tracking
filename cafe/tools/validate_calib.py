"""Dört kamera kalibrasyonunun ölçümsüz doğrulaması (adım 5). Eşikler aşağıda.

V1  Birini dışarıda bırakma: her F/T landmark'ı çıkarılıp kalibrasyon yeniden çözülür; landmark bir kameradan kendi
    düzlemine (z = 0 ya da masa yüksekliği) taşınıp diğer kameralara izdüşürülür. Medyan <= 6, %90 <= 15, en çok
    <= 22 px; görüntü kenarına yakın (r > 0,8) gözlemler ayrıca, <= 30 px.
V4  Aynı kişinin aynı karede farklı kameralardaki ayak noktaları zeminde: etiketli kişiler
    (tests/data/d_s01_identities.json). Medyan <= 0,30 m, %90 <= 0,60 m.
V5  Yapısal makullük: kamera yüksekliği 1,8–3,5 m; etiketli kişilerin kutudan kestirilen boyu kameralar arasında
    <= %5 farklı.
V8  Bootstrap: landmark'ların %80'iyle 30 kez yeniden çözüm; kamera başına zemin ızgarasında konum sapması.
    Izgara noktalarının sapması medyanı <= 0,3 m.

Çıktı: outputs/calibration/validation.json ve geçti/kaldı tablosu."""
import argparse
import json
from itertools import combinations

import numpy as np

from cafe import config
from cafe.tools.bundle_calib import load_points, solve
from cafe.multicam.camera_model import load_cameras
from cafe.multicam.lens import undistort_points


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
    failed_runs = 0
    cam_ids = sorted(cams)
    for i, p in enumerate(data["points"]):
        if p["type"] not in "FT" or len(p["obs"]) < 2 or p.get("hint") or p.get("skip") or p.get("source") == "people":
            continue
        rest = dict(data, points=data["points"][:i] + data["points"][i + 1:])
        try:
            problem, x, _ = solve(rest, lens_vp, cams=cam_ids, reference=cam_ids[0], k_starts=(k_start,), verbose=False)
        except ValueError:
            failed_runs += 1
            continue
        solved = problem.cameras(x)
        height = 0.0 if p["type"] == "F" else float(x[problem.table_index[p["group"]]]) \
            if p["group"] in problem.table_index else None
        if height is None:
            continue
        for e, r in transfer_errors(solved, p, height, problem.size):
            errors.append((e, r)); names.append(p["name"])
    e = np.array([x[0] for x in errors]) if errors else np.zeros(0)
    r = np.array([x[1] for x in errors]) if errors else np.zeros(0)
    inner, outer = stats(e[r <= .8]), stats(e[r > .8])
    ok = inner.get("n", 0) > 0 and inner["median"] <= 6 and inner["p90"] <= 15 and inner["max"] <= 22 \
        and (outer["n"] == 0 or outer["max"] <= 30)
    worst = sorted(zip(e, names), reverse=True)[:8]
    return {"inner": inner, "edge": outer, "worst": [[n, round(float(v), 1)] for v, n in worst],
            "failed_runs": failed_runs, "pass": bool(ok)}


def plan_distances(groups, to_plan):
    out = []
    for cams in groups.values():
        pos = {c: to_plan(c, foot) for c, (foot, _) in cams.items()}
        out += [float(np.linalg.norm(pos[a] - pos[b])) for a, b in combinations(sorted(pos), 2)]
    return out


def labelled_people(cams, seq="D_s01"):
    """(kare, ad) -> {kamera: (ayak, baş)}: elle etiketlenmiş kişilerin (yalnız D_s01: tests/data/d_s01_identities.json) kutuları."""
    if seq != "D_s01":
        return {}
    labels = json.loads((config.ROOT / "tests" / "data" / "d_s01_identities.json").read_text(encoding="utf-8"))
    people = {}
    for name, refs in labels["people"].items():
        for cam, frame, x1, y1, x2, y2 in refs:
            if cam in cams:
                people.setdefault((frame, name), {})[cam] = (((x1 + x2) / 2, y2), ((x1 + x2) / 2, y1))
    return {k: v for k, v in people.items() if len(v) > 1}


def v4(cams, people):
    res = stats(plan_distances(people, lambda c, p: cams[c].to_plan(np.float64([p]))[0]))
    res["pass"] = bool(res.get("n", 0) > 0 and res["median"] <= .30 and res["p90"] <= .60)
    return res


def person_height(cam, foot, head):
    """Ayak krokide P ise baş ışınının P'deki dikey doğruya en yakın noktasının yüksekliği."""
    P = cam.to_plan(np.float64([foot]))[0]
    u = undistort_points(np.float64([head]), cam.k, cam.size)[0]
    d = cam.R.T @ np.linalg.inv(cam.K) @ np.array([u[0], u[1], 1.0])
    # C + s d ile (P, z) dikey doğrusu arasında en yakın nokta: yataydaki uzaklığı en küçükleyen s.
    h = d[:2]
    s = (P - cam.C[:2]) @ h / (h @ h)
    return float(cam.C[2] + s * d[2])


def v5(cams, people):
    heights = {c: [] for c in cams}
    for group in people.values():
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
    cam_ids = sorted(cams)
    samples = {c: [] for c in cam_ids}
    pixels = {}
    for c in cam_ids:
        cam = cams[c]
        X = np.column_stack([xy, np.zeros(len(xy))])
        q = cam.project(X)
        ok = (cam.depth(X) > .5) & (q[:, 0] > 30) & (q[:, 0] < cam.size[0] - 30) & (q[:, 1] > 30) & (q[:, 1] < cam.size[1] - 30)
        pixels[c] = q[ok]
    failed_runs = 0
    for _ in range(runs):
        keep = rng.random(len(data["points"])) < .8
        sub = dict(data, points=[p for p, k in zip(data["points"], keep) if k])
        try:
            problem, x, _ = solve(sub, lens_vp, cams=cam_ids, reference=cam_ids[0], k_starts=(k_start,), verbose=False)
        except ValueError:
            failed_runs += 1
            continue
        solved = problem.cameras(x)
        if set(solved) != set(cam_ids):
            failed_runs += 1
            continue
        # Her çözümün dünya çerçevesi biraz farklı olabilir: referans çözüme yansımasız benzerlik dönüşümüyle hizalanır.
        ref = np.vstack([cams[c].to_plan(pixels[c]) for c in cam_ids if len(pixels[c])])
        est = np.vstack([solved[c].to_plan(pixels[c]) for c in cam_ids if len(pixels[c])])
        a, b = est - est.mean(0), ref - ref.mean(0)
        u, sv, vt = np.linalg.svd(a.T @ b)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
            sv[-1] *= -1
        Rot = u @ vt
        scale = float(sv.sum() / max(float((a * a).sum()), 1e-12))
        start = 0
        for c in cam_ids:
            n = len(pixels[c])
            if n:
                samples[c].append((est[start:start + n] - est.mean(0)) * scale @ Rot + ref.mean(0))
                start += n
    res = {"failed_runs": failed_runs}
    for c, runs_c in samples.items():
        if len(runs_c) < 3:
            continue
        sd = np.linalg.norm(np.std(np.stack(runs_c), axis=0), axis=1)
        res[str(c)] = {"median_sd_m": round(float(np.median(sd)), 3), "share_below_0_3": round(float(np.mean(sd <= .3)), 2)}
    cam_results = [v for k, v in res.items() if k not in ("pass", "failed_runs")]
    res["pass"] = bool(cam_results and all(v["median_sd_m"] <= .3 for v in cam_results))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="D_s01")
    p.add_argument("--bootstrap", type=int, default=30)
    p.add_argument("--skip", nargs="*", default=[], help="atlanacak testler, örn. V1 V8")
    a = p.parse_args()
    data = load_points(a.seq)
    lens_vp = json.loads((config.seq_config(a.seq, "lens_vp")).read_text(encoding="utf-8"))
    cams = load_cameras(config.seq_config(a.seq, "cameras"))
    k_start = float(next(iter(cams.values())).k)
    result = {}
    if "V1" not in a.skip:
        result["V1"] = v1(data, lens_vp, cams, k_start)
    people = labelled_people(cams, a.seq)
    if "V4" not in a.skip:
        result["V4"] = v4(cams, people)
    if "V5" not in a.skip:
        result["V5"] = v5(cams, people)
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
