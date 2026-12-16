"""Dört kamerayı landmark ve çizgilerden birlikte kalibre eden demet ayarlaması (dört kamera kalibrasyonu, adım 4).

Girdi: scenes/<mekân>/<seq>/landmarks.json (cafe/tools/landmark_tool.py) ve scenes/<mekân>/<seq>/lens_vp.json (cafe/tools/calib_lines.py).
Bilinmeyenler: ortak odak f ve lens katsayısı k, kamera başına dönme ve merkez, landmark konumları, masa grubu
yükseklikleri, zemin ve dikey çizgiler. Kalıntı ham pikselde (çizgilerde düzeltilmiş pikselde) ölçülür, Cauchy kaybıyla
sağlamlaştırılır.

- F: z = 0; "under": "<ad>" alanı olan F (masa ayağı) o noktanın tam altındadır (aynı X, Y). T: grup başına ortak yükseklik; grup 1 (orta masa) 0,74 ± 0,02 m öncülüyle ölçeği verir, diğer gruplar
  serbest (zayıf öncül 0,74 ± 0,15 m). V: aynı gruptaki uçlar aynı X, Y. S: serbest 3B nokta.
- "hint": true olan noktalar (ör. masa üstündeki eşyalar) yalnız köşe eşlemesinde yön ipucudur, çözüme girmez.
  "skip": true olan nokta ve çizgiler (landmark_tool'da "çözüme katma") hiç kullanılmaz.
  "weight" alanı gözlem ağırlığıdır (ör. kişi köprüsü ve otomatik SIFT noktaları için < 1).
- L: zemin doğrusu X cos(a) + Y sin(a) = r; uçların doğrunun görüntüsüne uzaklığı. D: (X, Y)'deki dikey doğru.
- Ayar serbestliği: ilk noktanın X, Y'si 0; referans kameranın yatay bakış yönü başlangıçtaki gibi kalır.
- Başlatma: kaçış noktalarından R; dünya eksenlerinin kamera başına 90°'lik dönme belirsizliği, R bilinirken doğrusal
  çözülen merkez ve noktaların en küçük kalıntısıyla seçilir. k için birden çok başlangıç denenir.

- --lens-prior <seq>: aynı kamera modelinin kalibre edilmiş başka bir sekansındaki f ve k öncül olur (f ± %2, k ± 0,01).
  Az zemin noktası olan mekânlarda f ile k birbirinin yerine geçebiliyor; öncül bu belirsizliği kapatır.

Çıktı: scenes/<mekân>/<seq>/cameras.json (kameralar, landmark konumları, hatalar)."""
import argparse
import json
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative, group_columns
from scipy.sparse import lil_matrix

from cafe import config
from cafe.multicam.camera_model import Camera, save_cameras
from cafe.multicam.lens import undistort_points

SIGMA_PX = 2.0
TABLE = (0.74, 0.02)
OTHER_TABLE = (0.74, 0.15)


def rot_z(quarter):
    c, s = np.round(np.cos(quarter * np.pi / 2)), np.round(np.sin(quarter * np.pi / 2))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def skew(d):
    return np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])


def yaw(R):
    forward = R[2]
    return np.arctan2(forward[1], forward[0])


class Problem:
    """Landmark verisinden bilinmeyen vektörünün düzeni ve gözlem dizileri."""

    def __init__(self, data, cams, reference, lens_prior=None):
        self.lens_prior = lens_prior  # (f, k, f göreli sd, k sd) ya da None
        self.size = tuple(data["image_size"])
        self.cams = [c for c in cams if any(str(c) in it["obs"] for it in data["points"] + data["lines"])]
        if reference not in self.cams:
            raise ValueError(f"cam{reference} hiç gözlem içermiyor")
        self.reference = reference
        n = 2 + 6 * len(self.cams)
        groups_v, groups_t = {}, {}
        counts_v = {}
        for p in data["points"]:
            if p["type"] == "V":
                counts_v[p["group"]] = counts_v.get(p["group"], 0) + len(p["obs"])
        self.points, ix, iy, iz = [], [], [], []
        placed = {}
        # "under" bağlı F noktaları (ör. masa ayağı -> köşe) bağlandıkları noktanın X, Y'sini paylaşır; sonra işlenir.
        for p in sorted(data["points"], key=lambda p: "under" in p):
            kind, seen = p["type"], len(p["obs"])
            if p.get("hint") or p.get("skip") or seen == 0 or (kind == "S" and seen < 2) or (kind == "V" and counts_v[p["group"]] < 2):
                continue
            if kind == "F" and p.get("under") in placed:
                (x, y), z = placed[p["under"]], -1
            elif kind == "V":
                if p["group"] not in groups_v:
                    groups_v[p["group"]] = (n, n + 1)
                    n += 2
                x, y = groups_v[p["group"]]
                z, n = n, n + 1
            else:
                x, y, n = n, n + 1, n + 2
                z = -1
                if kind == "T":
                    if p["group"] not in groups_t:
                        groups_t[p["group"]] = n
                        n += 1
                    z = groups_t[p["group"]]
                elif kind == "S":
                    z, n = n, n + 1
            self.points.append(p)
            placed[p["name"]] = (x, y)
            ix.append(x); iy.append(y); iz.append(z)
        if 1 not in groups_t:
            raise ValueError("Ölçek için orta masada (T grup 1) en az bir nokta gerekli")
        self.ix, self.iy, self.iz = np.array(ix), np.array(iy), np.array(iz)
        self.table_index = groups_t
        self.lines = []
        for line in data["lines"]:
            if line.get("skip"):
                continue
            obs = {c: e for c, e in line["obs"].items() if int(c) in self.cams and len(e) == 2}
            if (line["type"] == "L" and len(obs) >= 2) or (line["type"] == "D" and obs):
                self.lines.append({**line, "obs": obs, "index": n})
                n += 2
        self.n = n
        self.obs, weights = [], []  # (point row, camera row, raw x, raw y), gözlem ağırlığı
        for j, p in enumerate(self.points):
            for c, xy in p["obs"].items():
                if int(c) in self.cams:
                    self.obs.append((j, self.cams.index(int(c)), *xy))
                    weights.append(float(p.get("weight", 1.0)))
        self.obs = np.array(self.obs, dtype=float).reshape(-1, 4)
        self.weights = np.array(weights)
        self.line_obs = [(i, self.cams.index(int(c)), np.float64(e)) for i, l in enumerate(self.lines)
                         for c, e in l["obs"].items() if int(c) in self.cams]

    def cameras(self, x):
        out = {}
        for i, c in enumerate(self.cams):
            R = cv2.Rodrigues(x[2 + 6 * i:5 + 6 * i])[0]
            out[c] = Camera(x[0], x[1], R, x[5 + 6 * i:8 + 6 * i], self.size)
        return out

    def structure(self, x):
        X = np.zeros((len(self.points), 3))
        X[:, 0], X[:, 1] = x[self.ix], x[self.iy]
        X[:, 2] = np.where(self.iz >= 0, x[np.maximum(self.iz, 0)], 0.0)
        return X

    def residuals(self, x, yaw0, lines=True):
        cams = self.cameras(x)
        X = self.structure(x)
        out = []
        for i, c in enumerate(self.cams):
            m = self.obs[:, 1] == i
            rows = self.obs[m]
            if len(rows):
                r = (cams[c].project(X[rows[:, 0].astype(int)]) - rows[:, 2:]) / SIGMA_PX
                out.append((r * self.weights[m, None]).ravel())
        if lines:
            corrected = {}
            for li, ci, ends in self.line_obs:
                cam = cams[self.cams[ci]]
                line = self.lines[li]
                a, b = x[line["index"]], x[line["index"] + 1]
                if line["type"] == "L":
                    l = np.linalg.inv(cam.plane_homography()).T @ np.array([np.cos(a), np.sin(a), -b])
                else:
                    p = cam.project(np.array([[a, b, 0.0], [a, b, 1.5]]), raw=False)
                    l = np.cross([*p[0], 1], [*p[1], 1])
                l = l / (np.linalg.norm(l[:2]) + 1e-12)
                key = (li, ci)
                if key not in corrected:
                    corrected[key] = undistort_points(ends, cam.k, self.size)
                out.append((corrected[key] @ l[:2] + l[2]) / SIGMA_PX)
        priors = []
        for g, idx in self.table_index.items():
            mean, sd = TABLE if g == 1 else OTHER_TABLE
            priors.append((x[idx] - mean) / sd)
        priors += [100 * x[self.ix[0]], 100 * x[self.iy[0]]]
        if self.lens_prior:
            f, k, f_sd, k_sd = self.lens_prior
            priors += [(x[0] - f) / (f * f_sd), (x[1] - k) / k_sd]
        ref = self.cams.index(self.reference)
        priors.append(1000 * np.angle(np.exp(1j * (yaw(cv2.Rodrigues(x[2 + 6 * ref:5 + 6 * ref])[0]) - yaw0))))
        out.append(np.array(priors))
        return np.concatenate(out)

    def sparsity(self):
        """Jacobian'ın sıfır olmayan yerleri (residuals ile aynı sıra); sayısal türevi bilinmeyen sayısından bağımsız kılar."""
        rows = []
        for i in range(len(self.cams)):
            cam = list(range(2 + 6 * i, 8 + 6 * i))
            for j in self.obs[self.obs[:, 1] == i, 0].astype(int):
                cols = [0, 1, *cam, self.ix[j], self.iy[j]] + ([self.iz[j]] if self.iz[j] >= 0 else [])
                rows += [cols, cols]
        for li, ci, _ in self.line_obs:
            idx = self.lines[li]["index"]
            cols = [0, 1, *range(2 + 6 * ci, 8 + 6 * ci), idx, idx + 1]
            rows += [cols, cols]
        rows += [[idx] for idx in self.table_index.values()]
        rows += [[self.ix[0]], [self.iy[0]]]
        if self.lens_prior:
            rows += [[0], [1]]
        ref = self.cams.index(self.reference)
        rows.append(list(range(2 + 6 * ref, 5 + 6 * ref)))
        S = lil_matrix((len(rows), self.n), dtype=int)
        for r, cols in enumerate(rows):
            S[r, cols] = 1
        return S

    def point_errors(self, x):
        cams = self.cameras(x)
        X = self.structure(x)
        err = np.zeros(len(self.obs))
        for i, c in enumerate(self.cams):
            m = self.obs[:, 1] == i
            if m.any():
                err[m] = np.linalg.norm(cams[c].project(X[self.obs[m, 0].astype(int)]) - self.obs[m, 2:], axis=1)
        return err


def linear_init(problem, f, k, rotations):
    """R, f, k bilinirken kamera merkezleri ve noktalar: (X - C) x d = 0 doğrusal denklemleri."""
    x = np.zeros(problem.n)
    x[0], x[1] = f, k
    for i, c in enumerate(problem.cams):
        x[2 + 6 * i:5 + 6 * i] = cv2.Rodrigues(rotations[c])[0].ravel()
    centre = np.asarray(problem.size, float) / 2
    Kinv = np.linalg.inv(np.array([[f, 0, centre[0]], [0, f, centre[1]], [0, 0, 1.0]]))
    unknown = sorted({5 + 6 * i + a for i in range(len(problem.cams)) for a in range(3)}
                     | set(problem.ix) | set(problem.iy) | set(problem.iz[problem.iz >= 0]))
    fixed = {problem.table_index[1]: TABLE[0]}
    unknown = [u for u in unknown if u not in fixed]
    col = {u: i for i, u in enumerate(unknown)}
    rows, rhs = [], []
    uv = undistort_points(problem.obs[:, 2:], k, problem.size)
    for (j, ci, _, _), u in zip(problem.obs, uv):
        j, ci = int(j), int(ci)
        d = rotations[problem.cams[ci]].T @ Kinv @ np.array([u[0], u[1], 1.0])
        M = skew(d / np.linalg.norm(d))
        A = np.zeros((3, len(unknown)))
        b = np.zeros(3)
        for axis, idx in enumerate((problem.ix[j], problem.iy[j], problem.iz[j])):
            if idx in col:
                A[:, col[idx]] += M[:, axis]
            elif idx in fixed:
                b -= M[:, axis] * fixed[idx]
        for axis in range(3):
            A[:, col[5 + 6 * ci + axis]] -= M[:, axis]
        rows.append(A); rhs.append(b)
    for idx in (problem.ix[0], problem.iy[0]):
        A = np.zeros((1, len(unknown)))
        A[0, col[idx]] = 100
        rows.append(A); rhs.append(np.zeros(1))
    # Tüm noktalar aynı bilinen yükseklikteyse denklemlerin her şeyi o düzlemde tek noktaya toplayan sıfır çözümü
    # var; tipik kamera yüksekliğine (2,5 m) zayıf bir bağ bunu önler. Yalnız başlatmada kullanılır.
    for i in range(len(problem.cams)):
        A = np.zeros((1, len(unknown)))
        A[0, col[7 + 6 * i]] = .05
        rows.append(A); rhs.append(np.array([.05 * 2.5]))
    sol = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    for u, v in zip(unknown, sol):
        x[u] = v
    for idx, v in fixed.items():
        x[idx] = v
    for g, idx in problem.table_index.items():
        if g != 1 and not np.isfinite(x[idx]):
            x[idx] = TABLE[0]
    cams = problem.cameras(x)
    for line in problem.lines:
        c, ends = next(iter(line["obs"].items()))
        floor = cams[int(c)].to_plan(np.float64(ends))
        if line["type"] == "L":
            d = floor[1] - floor[0]
            a = np.arctan2(d[0], -d[1])
            x[line["index"]], x[line["index"] + 1] = a, floor[0] @ [np.cos(a), np.sin(a)]
        else:
            x[line["index"]:line["index"] + 2] = floor[int(np.argmax(np.float64(ends)[:, 1]))]
    return x


def initialise(problem, f, k, rotations):
    """Referans dışındaki her kamerada dünya eksenlerinin 90°'lik dönmesini dener; en küçük kalıntılıyı seçer."""
    others = [c for c in problem.cams if c != problem.reference]
    best = None
    for quarters in product(range(4), repeat=len(others)):
        R = dict(rotations)
        for c, q in zip(others, quarters):
            R[c] = rotations[c] @ rot_z(q)
        x = linear_init(problem, f, k, R)
        cams = problem.cameras(x)
        X = problem.structure(x)
        # Tek kamerada görülen ve yüksekliği bilinmeyen noktalar doğrusal çözümde kötü belirlenebilir; eşleme,
        # gözlemlerin büyük çoğunluğu kameranın önündeyse geçerli sayılır.
        front = np.mean([cams[problem.cams[int(ci)]].depth(X[int(j)])[0] > 0 for j, ci, _, _ in problem.obs])
        if front < .9:
            continue
        score = (-round(front, 2), np.median(problem.point_errors(x)))
        if best is None or score < best[0]:
            best = (score, x)
    if best is None:
        raise ValueError("Hiçbir eksen eşlemesinde noktalar kameraların önüne düşmedi")
    x = best[1]
    return x, {c: cv2.Rodrigues(x[2 + 6 * i:5 + 6 * i])[0] for i, c in enumerate(problem.cams)}


def load_points(seq, people=True):
    """scenes/<mekân>/<seq>/landmarks.json; varsa ve istenirse scenes/<mekân>/<seq>/people_bridge.json noktaları eklenir."""
    data = json.loads((config.seq_config(seq, "landmarks")).read_text(encoding="utf-8"))
    bridge = config.seq_config(seq, "people_bridge")
    if people and bridge.exists():
        data = dict(data, points=data["points"] + json.loads(bridge.read_text(encoding="utf-8"))["points"])
    return data


def solve(data, lens_vp, cams=(13, 14, 15, 16), reference=15, k_starts=(-0.26, -0.32, -0.38, -0.44), verbose=True,
          lens_prior=None):
    problem = Problem(data, list(cams), reference, lens_prior)
    if lens_prior:
        k_starts = (lens_prior[1],)
    rotations = {int(c): np.asarray(v["R"]) for c, v in lens_vp["cameras"].items() if int(c) in problem.cams}
    missing = set(problem.cams) - set(rotations)
    if missing:
        raise ValueError(f"Kaçış noktası dönmesi yok: {sorted(missing)}")
    sweep = sorted(lens_vp["sweep"], key=lambda r: r["k"])
    ks = [r["k"] for r in sweep]
    fs = [np.nanmedian([v for v in r["f"].values() if v is not None]) for r in sweep]
    yaw0 = yaw(rotations[reference])
    best, profile, chosen = None, [], None
    S = problem.sparsity().tocsc()
    groups = group_columns(S)

    def jac(x, *args):
        # Seyrek yapıyla sayısal türev (maliyet bilinmeyen sayısından bağımsız), kesin çözücü için yoğun matris.
        return approx_derivative(problem.residuals, x, args=args, sparsity=(S, groups)).toarray()

    for k0 in k_starts:
        f0 = float(np.interp(k0, ks, fs))
        # Eksen eşlemesi (90°'lik dönmeler) bir kez seçilir, diğer k başlangıçlarında aynısı kullanılır.
        if chosen is None:
            x0, chosen = initialise(problem, f0, k0, rotations)
        else:
            x0 = linear_init(problem, f0, k0, chosen)
        # Önce kareler toplamı (Cauchy kaybı kötü başlangıçta f ve k'yı kilitleyebiliyor), sonra sağlam kayıp.
        res = least_squares(problem.residuals, x0, jac=jac, args=(yaw0,), x_scale="jac", tr_solver="exact")
        res = least_squares(problem.residuals, res.x, jac=jac, args=(yaw0,), loss="cauchy", f_scale=1.5,
                            tr_solver="exact")
        err = problem.point_errors(res.x)
        profile.append({"k_start": k0, "k": float(res.x[1]), "f": float(res.x[0]), "cost": float(res.cost),
                        "median_px": float(np.median(err))})
        if verbose:
            print(f"başlangıç k={k0:+.2f}: k={res.x[1]:+.3f}, f={res.x[0]:.0f}, maliyet {res.cost:.1f}, "
                  f"medyan {np.median(err):.2f} px")
        if best is None or res.cost < best.cost:
            best = res
    return problem, best.x, profile


def report(problem, x):
    err = problem.point_errors(x)
    X = problem.structure(x)
    per = {}
    for (j, ci, _, _), e in zip(problem.obs, err):
        per.setdefault(problem.points[int(j)]["name"], {})[str(problem.cams[int(ci)])] = round(float(e), 2)
    return {"rms_px": float(np.sqrt(np.mean(err ** 2))), "median_px": float(np.median(err)),
            "max_px": float(err.max()), "observations": int(len(err)),
            "landmarks": {p["name"]: X[j].round(4).tolist() for j, p in enumerate(problem.points)},
            "table_heights": {str(g): round(float(x[i]), 4) for g, i in problem.table_index.items()},
            "errors_px": per}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="D_s01")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--reference", type=int, default=15)
    p.add_argument("--no-people", action="store_true", help="kişi köprüsü noktalarını kullanma")
    p.add_argument("--lens-prior", metavar="SEQ", help="f ve k öncülü bu sekansın cameras.json'undan (ör. D_s01)")
    a = p.parse_args()
    data = load_points(a.seq, not a.no_people)
    lens_vp = json.loads((config.seq_config(a.seq, "lens_vp")).read_text(encoding="utf-8"))
    prior = None
    if a.lens_prior:
        ref = next(iter(json.loads(config.seq_config(a.lens_prior, "cameras").read_text(encoding="utf-8"))["cameras"].values()))
        prior = (float(ref["f"]), float(ref["k"]), 0.02, 0.01)
        print(f"lens öncülü {a.lens_prior}: f={prior[0]:.0f}, k={prior[1]:+.3f}")
    problem, x, profile = solve(data, lens_vp, a.cams, a.reference, lens_prior=prior)
    cams = problem.cameras(x)
    rep = report(problem, x)
    vp_k, vp_f = (prior[1], prior[0]) if prior else (lens_vp["selected"]["k"], lens_vp["selected"]["f"])
    gate = {"rms_ok": bool(rep["rms_px"] <= 3), "max_ok": bool(rep["max_px"] <= 10),
            "lens_ok": bool(abs(x[0] / vp_f - 1) <= .15 and abs(x[1] - vp_k) <= .15 * abs(vp_k))}
    save_cameras(config.seq_config(a.seq, "cameras"), a.seq, cams, k_profile=profile, gate=gate, **rep)
    print(f"\nf={x[0]:.0f} px, k={x[1]:+.3f}, masa yükseklikleri {rep['table_heights']}")
    for c, cam in cams.items():
        print(f"cam{c}: merkez {np.round(cam.C, 2)} m, yükseklik {cam.C[2]:.2f} m")
    print(f"gözlem {rep['observations']}, RMS {rep['rms_px']:.2f} px, medyan {rep['median_px']:.2f}, "
          f"en çok {rep['max_px']:.1f} px")
    bad = sorted(((e, n, c) for n, d in rep["errors_px"].items() for c, e in d.items() if e > 10), reverse=True)
    for e, n, c in bad:
        print(f"  şüpheli: {n} cam{c} {e:.1f} px")
    print("kapı: " + ", ".join(f"{k} {'GEÇTİ' if v else 'KALDI'}" for k, v in gate.items()))


if __name__ == "__main__":
    main()
