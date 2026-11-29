"""Yeni bir video kesitini tek komutla işler: arka plan, referans sekansa eşleme, kalibrasyon ve masa bölgesi aktarımı,
çok kameralı takip. Aynı mekân ve yalnız dönmüş kameralar için kod değişikliği gerekmez.

    venv\\Scripts\\python.exe tools/run_clip.py --input <klasör> --name <ad> [--reference E_s01]

Girdi klasörü: kamera başına bir video, `camNN*.mp4` ya da `camNN/video.mp4` (kamera numarası addan okunur).
Videolar baştan senkron varsayılır; en kısa videoda durulur.

Kamera başına kapı (referans sekansa göre): inlier >= 100, kalıntı medyanı <= 2 px, saf dönmeden sapma <= 0,02.
Kapıdan geçemeyen kamera (taşınmış ya da çok farklı görüntü) geometriden çıkarılır ve yalnız görünüşle eşlenir;
bu durum ekrana ve run.json'a uyarı olarak yazılır.

Çıktı: outputs/multicam/<ad>_camNN_.../ (video, tracks.csv, run.json); ara dosyalar configs/<ad>_*.json,
data/cafe_rt/sequences/<ad>/camNN/zones.json, outputs/calibration/<ad>_camNN_bg.png."""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import config
from calib_assist import OUT, background_path, register, view
from camera_model import load_cameras
from runtime_io import open_source
from transfer_seq import rotation, transfer

MIN_INLIERS, MAX_RESIDUAL_PX, MAX_SPREAD = 100, 2.0, 0.02


def find_videos(folder):
    videos = {}
    for path in sorted(Path(folder).rglob("*.mp4")):
        match = re.search(r"cam(\d+)", path.as_posix(), re.IGNORECASE)
        if match:
            cam = int(match.group(1))
            if cam in videos:
                raise SystemExit(f"cam{cam} için birden çok video: {videos[cam]}, {path}")
            videos[cam] = path
    return videos


def video_background(path, every=10):
    with open_source(argparse.Namespace(video=str(path), seq=None, cam=None)) as source:
        frames = [image for i, (_, _, image) in enumerate(source[3]) if i % every == 0]
    if not frames:
        raise SystemExit(f"Video okunamadı: {path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--name", required=True, help="kesit adı (çıktı ve ara dosya adlarında)")
    p.add_argument("--reference", default="E_s01", help="kalibre edilmiş referans sekans")
    a = p.parse_args()
    videos = find_videos(a.input)
    if len(videos) < 2:
        raise SystemExit(f"{a.input}: en az iki kamera videosu gerekli, bulunan {sorted(videos)}")
    models = load_cameras(config.ROOT / "configs" / f"{a.reference}_cameras.json")
    k = next(iter(models.values())).k
    OUT.mkdir(parents=True, exist_ok=True)
    report, passed = {}, {}
    for cam, path in videos.items():
        bg = video_background(path)
        cv2.imwrite(str(background_path(a.name, cam)), bg)
        entry = {"video": str(path)}
        if cam not in models:
            entry["status"] = "kalibrasyon yok"
        else:
            reg = register(bg, view(a.reference, cam), k)
            if reg is None:
                entry["status"] = "eşleme bulunamadı"
            else:
                _, spread = rotation(np.asarray(reg["H"]), models[cam])
                entry.update(inliers=reg["inliers"], residual_px=reg["median_px"], shift_px=reg["shift_px"],
                             rotation_spread=round(spread, 4))
                ok = reg["inliers"] >= MIN_INLIERS and reg["median_px"] <= MAX_RESIDUAL_PX and spread <= MAX_SPREAD
                entry["status"] = "geçti" if ok else "kapıdan geçemedi"
                if ok:
                    passed[cam] = {key: reg[key] for key in ("H", "inliers", "median_px")}
        report[cam] = entry
        print(f"cam{cam}: {entry['status']}" + "".join(f", {key} {entry[key]}" for key in
                                                    ("inliers", "residual_px", "shift_px", "rotation_spread") if key in entry))
    if not passed:
        raise SystemExit("Hiçbir kamera referans sekansa eşlenemedi: yeni mekân ya da kameralar taşınmış; "
                         "bir kerelik kalibrasyon gerekli (docs/landmark_rehberi.md).")
    failed = sorted(set(videos) - set(passed))
    if failed:
        print(f"UYARI: {', '.join(f'cam{c}' for c in failed)} geometriden çıkarıldı, yalnız görünüşle eşlenecek.")
    configs = config.ROOT / "configs"
    (configs / f"{a.name}_transfer.json").write_text(json.dumps(
        {"sequence": a.name, "reference": a.reference, "k": k, "cameras": {str(c): v for c, v in passed.items()}},
        indent=1), encoding="utf-8")
    angles = transfer(a.name, a.reference, pilot=False)
    for c, (angle, _) in angles.items():
        report[c]["rotation_deg"] = round(angle, 2)
    tables = json.loads((configs / f"{a.name}_tables.json").read_text(encoding="utf-8"))
    tables = {key: value for key, value in tables.items() if not key.isdigit() or int(key) in passed}
    (configs / f"{a.name}_tables.json").write_text(json.dumps(tables, indent=1), encoding="utf-8")

    import run_multicam
    cams = sorted(videos)
    args = argparse.Namespace(seq=a.name, cams=cams, calibration=None, epipolar=None,
                              cameras=configs / f"{a.name}_cameras.json", tables=configs / f"{a.name}_tables.json",
                              videos=[videos[c] for c in cams], tag=None)
    run_multicam.run(args)
    target = config.OUT_DIR / "multicam" / "_".join([a.name, *(f"cam{c:02d}" for c in cams)])
    meta = json.loads((target / "run.json").read_text(encoding="utf-8"))
    meta["clip"] = {"input": str(a.input), "reference": a.reference,
                    "cameras": {str(c): v for c, v in report.items()}, "geometry_excluded": failed}
    (target / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"kare {meta['frames']}, ortak kimlik (G) taşıyan gözlem %{100 * meta['share_with_gid']:.0f}")
    print(target)


if __name__ == "__main__":
    main()
