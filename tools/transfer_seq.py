"""Bir sekansın kalibrasyonunu ve bölgelerini, kameraların yalnız döndüğü başka bir sekansa taşır.

Girdi: configs/<hedef>_transfer.json (tools/calib_assist.py seqreg: hedef sekansın lens düzeltilmiş pikselleri ->
kaynak sekans). Kamera merkezi değişmediği için bu homografi K R_rel K^-1'dir; kamera modelinde R_hedef = R_rel^T R_kaynak.
Ham pikseldeki her şey (bölgeler, elle kalibrasyon noktaları) lens düzelt -> ters homografi -> lens boz ile taşınır.

Yazılanlar (hedef sekans için):
- configs/<hedef>_cameras.json        kamera modelleri (kaynak: configs/<kaynak>_cameras.json)
- configs/<hedef>_tables.json         ortak masa eşlemesi (aynen kopya)
- configs/<hedef>_cam15_cam16.json ve _epipolar.json   elle kurulan pilot kalibrasyon, noktaları taşınmış ve yeniden doğrulanmış
- data/.../<hedef>/camXX/zones.json   masa ve diğer bölgeler, köşeleri taşınmış"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from camera_model import Camera, load_cameras, save_cameras
from epipolar import calibrate_fundamental, fit_tabletop
from lens import distort_points, undistort_points
from pair_calibration import calibrate


def mover(H, k, size):
    """Kaynak sekansın ham pikselleri -> hedef sekansın ham pikselleri."""
    Hinv = np.linalg.inv(H)

    def move(points):
        u = undistort_points(np.float64(points).reshape(-1, 2), k, size)
        q = np.column_stack([u, np.ones(len(u))]) @ Hinv.T
        return distort_points(q[:, :2] / q[:, 2:], k, size)
    return move


def rotation(H, cam):
    M = np.linalg.inv(cam.K) @ H @ cam.K
    M /= np.cbrt(np.linalg.det(M))
    U, s, Vt = np.linalg.svd(M)
    return U @ Vt, float(np.abs(s - 1).max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", required=True, help="hedef sekans")
    p.add_argument("--source", default="E_s01")
    a = p.parse_args()
    transfer(a.seq, a.source)


def transfer(seq, source, pilot=True):
    """Dönüş: {kamera: (dönme açısı derece, saf dönmeden sapma)}."""
    a = argparse.Namespace(seq=seq, source=source)
    info = {}
    transfer = json.loads((config.ROOT / "configs" / f"{a.seq}_transfer.json").read_text(encoding="utf-8"))
    if transfer["reference"] != a.source:
        raise SystemExit(f"Aktarım {transfer['reference']} sekansına göre, kaynak {a.source}")
    models = load_cameras(config.ROOT / "configs" / f"{a.source}_cameras.json")
    moved, movers = {}, {}
    for c, t in transfer["cameras"].items():
        c, H = int(c), np.asarray(t["H"])
        cam = models[c]
        if abs(transfer["k"] - cam.k) > 1e-3:
            raise SystemExit(f"Aktarım k={transfer['k']}, kamera modeli k={cam.k}: seqreg'i --k {cam.k:.3f} ile çalıştırın")
        R_rel, spread = rotation(H, cam)
        moved[c] = Camera(cam.f, cam.k, R_rel.T @ cam.R, cam.C, cam.size)
        movers[c] = mover(H, cam.k, cam.size)
        angle = np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1, 1)))
        print(f"cam{c}: dönme {angle:.2f}°, homografinin saf dönmeden sapması {spread:.3f}")
        info[c] = (float(angle), spread)
        src = config.DATA_DIR / a.source / f"cam{c:02d}" / "zones.json"
        dst = config.DATA_DIR / a.seq / f"cam{c:02d}" / "zones.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists() and not dst.exists():
            zones = json.loads(src.read_text(encoding="utf-8"))
            w, h = cam.size
            for zone in zones["zones"]:
                q = movers[c](zone["points"])
                zone["points"] = [[int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))] for x, y in q]
            dst.write_text(json.dumps(zones, indent=1), encoding="utf-8")
    out = config.ROOT / "configs"
    save_cameras(out / f"{a.seq}_cameras.json", a.seq, moved, source=a.source)
    tables = out / f"{a.source}_tables.json"
    if tables.exists():
        (out / f"{a.seq}_tables.json").write_text(tables.read_text(encoding="utf-8"), encoding="utf-8")
    pilot_file = out / f"{a.source}_cam15_cam16.json"
    if not (pilot and pilot_file.exists() and {15, 16} <= movers.keys()):
        return info
    d = json.loads(pilot_file.read_text(encoding="utf-8"))
    w, h = models[15].size

    def move(pairs):
        # Kamera dönünce görüntüden çıkan noktalar atlanır.
        out = [[[round(float(v), 1) for v in movers[15]([p15])[0]], [round(float(v), 1) for v in movers[16]([p16])[0]]]
               for p15, p16 in pairs]
        return [q for q in out if all(0 <= x < w and 0 <= y < h for x, y in q)]
    res = calibrate(a.seq, [15, 16], d["image_sizes"], move(d["fit"]), move(d["check"]), d["tables"])
    (out / f"{a.seq}_cam15_cam16.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf8")
    print("pilot zemin kontrol hataları (px):", np.round(res["check_errors_px"], 1))
    e = json.loads((out / f"{a.source}_cam15_cam16_epipolar.json").read_text(encoding="utf-8"))
    sizes = e["image_sizes"]
    fit, check = move(e["fit"]), move(e["check"])
    try:
        _, errors = calibrate_fundamental(a.seq, [15, 16], sizes, fit, check)
    except ValueError as exc:
        # Örneğin bir landmark sekanslar arasında yer değiştirmişse: pilot bu sekansta yalnız zeminle çalışır.
        print(f"pilot epipolar kalibrasyonu taşınamadı, atlandı: {exc}")
        return info
    result = dict(sequence=a.seq, cameras=[15, 16], image_sizes=sizes, fit=fit, check=check)
    if e.get("tabletop"):
        result["tabletop"] = move(e["tabletop"])
        fit_tabletop(result["tabletop"], sizes)
    (out / f"{a.seq}_cam15_cam16_epipolar.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("pilot epipolar kontrol hataları (px):", np.round(errors.max(axis=1), 1))
    return info


if __name__ == "__main__":
    main()
