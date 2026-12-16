"""Bir sekansın kalibrasyonunu ve bölgelerini, kameraların yalnız döndüğü başka bir sekansa taşır.

Girdi: scenes/<mekân>/<hedef>/transfer.json (cafe/tools/calib_assist.py seqreg: hedef sekansın lens düzeltilmiş pikselleri ->
kaynak sekans). Kamera merkezi değişmediği için bu homografi K R_rel K^-1'dir; kamera modelinde R_hedef = R_rel^T R_kaynak.
Ham pikseldeki her şey (bölgeler, elle kalibrasyon noktaları) lens düzelt -> ters homografi -> lens boz ile taşınır.

Yazılanlar (hedef sekans için):
- scenes/<mekân>/<hedef>/cameras.json        kamera modelleri (kaynak: scenes/<mekân>/<kaynak>/cameras.json)
- scenes/<mekân>/<hedef>/tables.json         ortak masa eşlemesi (aynen kopya)
- data/.../<hedef>/camXX/zones.json   masa ve diğer bölgeler, köşeleri taşınmış"""
import argparse
import json

import cv2
import numpy as np

from cafe import config
from cafe.multicam.camera_model import Camera, load_cameras, save_cameras
from cafe.multicam.lens import distort_points, undistort_points
from cafe.tracking import zones as zones_mod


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
    p.add_argument("--source", default="D_s01")
    a = p.parse_args()
    transfer(a.seq, a.source)


def transfer(seq, source):
    """Dönüş: {kamera: (dönme açısı derece, saf dönmeden sapma)}."""
    a = argparse.Namespace(seq=seq, source=source)
    info = {}
    transfer = json.loads((config.seq_config(a.seq, "transfer")).read_text(encoding="utf-8"))
    if transfer["reference"] != a.source:
        raise SystemExit(f"Aktarım {transfer['reference']} sekansına göre, kaynak {a.source}")
    models = load_cameras(config.seq_config(a.source, "cameras"))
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
        src = config.zones_path(a.source, c)
        dst = config.zones_path(a.seq, c)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists() and not dst.exists():
            data = json.loads(src.read_text(encoding="utf-8"))
            w, h = cam.size
            kept = []
            for zone in data["zones"]:
                q = movers[c](zone["points"])
                pts = [[int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))] for x, y in q]
                cand = {**zone, "points": pts}
                if cv2.contourArea(np.asarray(pts, np.float32)) <= 1.0:
                    print(f"UYARI: cam{c} {zone.get('type')} {zone.get('id', '')} kadraj dışına düştü, atlandı")
                    continue
                try:
                    zones_mod.validate({"image_size": [w, h], "zones": [dict(cand)]}, (w, h), legacy=True)
                except ValueError as exc:
                    print(f"UYARI: cam{c} {zone.get('type')} {zone.get('id', '')} geçersiz çokgen ({exc}), atlandı")
                    continue
                kept.append(cand)
            data["zones"] = kept
            data["image_size"] = [w, h]
            zones_mod.validate(data, (w, h), legacy=True)
            dst.write_text(json.dumps(data, indent=1), encoding="utf-8")
    save_cameras(config.seq_config(a.seq, "cameras"), a.seq, moved, source=a.source)
    tables = config.seq_config(a.source, "tables")
    if tables.exists():
        config.seq_config(a.seq, "tables").write_text(tables.read_text(encoding="utf-8"), encoding="utf-8")
    return info


if __name__ == "__main__":
    main()
