"""Dört kamerada landmark ve çizgi işaretleme aracı, tarayıcıda (dört kamera kalibrasyonu, adım 3).

    python -m cafe.tools.landmark_tool --seq E_s01 --cams 17 18 19 20

Aynı fiziksel nokta (masa köşesi, masa ayağının yere değdiği yer, poster köşesi...) her kamerada işaretlenir;
cafe/tools/bundle_calib.py kameraları bu noktalardan çözer. Öğe türleri:
  T  masa üstü köşesi (aynı gruptaki T'ler aynı yükseklikte; grup 1 = ölçeği veren masa, 0,74 m)
  F  zemine değen nokta (z = 0)          S  serbest 3B nokta (yükseklik bilinmiyor, en az 2 kamera)
  V  dikey çiftin bir ucu (aynı gruptaki V'ler aynı X, Y)
  L  zemin çizgisi (kamera başına iki uç, z = 0)    D  dikey çizgi (kamera başına iki uç)

Çıktı: scenes/<mekân>/<seq>/landmarks.json (her değişiklikte kaydedilir). Kalibrasyon (cameras.json) varsa çözülmüş
landmark'ların izdüşümü ve hatası (px) da gösterilir."""
import argparse
import json
import os
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from cafe import config
from cafe.multicam.camera_model import load_cameras

POINT_TYPES, LINE_TYPES = "FTVS", "LD"
PAGE = Path(__file__).with_name("landmark_tool.html")


def empty(seq, size):
    return {"sequence": seq, "image_size": list(size), "points": [], "lines": []}


def load(path, seq, size):
    if not path.exists():
        return empty(seq, size)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["sequence"] != seq or data["image_size"] != list(size):
        raise SystemExit(f"{path}: farklı sekans ya da çözünürlük")
    return data


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    Path(f.name).replace(path)


def revision(path):
    """Dosyanın sürümü (değişiklik zamanı); sayfa açıkken dosya dışarıdan değiştiyse eski sayfanın üstüne yazmasını önler."""
    return path.stat().st_mtime_ns if path.exists() else 0


def validate(data, seq, size, cams):
    """Tarayıcıdan gelen landmark dosyasını denetler; bundle_calib'in beklediği biçimi döndürür."""
    w, h = size
    cams = {str(c) for c in cams}

    def xy(v):
        if (not isinstance(v, list) or len(v) != 2 or not all(isinstance(t, (int, float)) for t in v)
                or not (0 <= v[0] < w and 0 <= v[1] < h)):
            raise ValueError(f"Geçersiz konum: {v}")
        return [round(float(v[0]), 1), round(float(v[1]), 1)]

    out = empty(seq, size)
    names = set()
    for section, kinds in (("points", POINT_TYPES), ("lines", LINE_TYPES)):
        for it in data[section]:
            name, kind = it["name"], it["type"]
            if not isinstance(name, str) or not name or name in names or kind not in kinds:
                raise ValueError(f"Geçersiz öğe: {name} / {kind}")
            names.add(name)
            entry = {"name": name, "type": kind, "obs": {}}
            if kind in "TV":
                if type(it.get("group")) is not int or it["group"] < 1:
                    raise ValueError(f"{name}: geçersiz grup")
                entry["group"] = it["group"]
            for key in ("note", "under", "hint", "weight", "skip"):
                if key in it and it[key] not in (None, ""):
                    entry[key] = it[key]
            for cam, obs in it["obs"].items():
                if cam not in cams:
                    raise ValueError(f"{name}: bilinmeyen kamera {cam}")
                if section == "points":
                    entry["obs"][cam] = xy(obs)
                else:
                    if not isinstance(obs, list) or not 1 <= len(obs) <= 2:
                        raise ValueError(f"{name}: çizgi ucu sayısı")
                    entry["obs"][cam] = [xy(e) for e in obs]
            out[section].append(entry)
    return out


def solution(seq, cams):
    """{landmark: {kamera: ham piksel}}: cameras.json'daki çözülmüş landmark'ların izdüşümü (yoksa boş)."""
    path = config.seq_config(seq, "cameras")
    if not path.exists():
        return {}
    cameras = load_cameras(path)
    landmarks = json.loads(path.read_text(encoding="utf-8")).get("landmarks", {})
    return {name: {str(c): cameras[c].project(np.float64(X))[0].round(1).tolist() for c in cams if c in cameras}
            for name, X in landmarks.items()}


def make_handler(seq, cams, size, out, backgrounds, frames):
    cache = {}
    lock = threading.Lock()

    def jpeg(cam, frame):
        key = (cam, frame)
        if key not in cache:
            if frame == 0:
                image = backgrounds[cam]
            else:
                image = cv2.imread(str(frames[cam][min(frame, len(frames[cam])) - 1]))
            cache[key] = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
        return cache[key]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, ctype="application/json", code=200):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path == "/":
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/state":
                return self.send({"sequence": seq, "cams": cams, "image_size": list(size),
                                  "frames": min(len(f) for f in frames.values()), "data": load(out, seq, size),
                                  "revision": revision(out),
                                  "solution": solution(seq, cams), "output": str(out)})
            if url.path == "/image":
                try:
                    cam, frame = int(q["cam"][0]), int(q.get("frame", ["0"])[0])
                except (KeyError, ValueError):
                    return self.send({"error": "geçersiz istek"}, code=400)
                if cam not in cams:
                    return self.send({"error": "bulunamadı"}, code=404)
                return self.send(jpeg(cam, frame), "image/jpeg")
            self.send({"error": "bulunamadı"}, code=404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                return self.send({"error": "bulunamadı"}, code=404)
            with lock:
                try:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if body.get("revision") != revision(out):
                        return self.send({"error": "dosya başka yerde değişti, sayfayı yenileyin (F5)"}, code=409)
                    save(out, validate(body["data"], seq, size, cams))
                except (KeyError, ValueError, TypeError, AttributeError) as exc:
                    return self.send({"error": str(exc)}, code=400)
                self.send({"ok": True, "revision": revision(out)})

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="D_s01")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--out", type=Path, help="varsayılan scenes/<mekân>/<seq>/landmarks.json")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8781)), help="doluysa sonraki boş port")
    p.add_argument("--no-browser", action="store_true", help="tarayıcıyı otomatik açma")
    a = p.parse_args()
    out = a.out or config.seq_config(a.seq, "landmarks")
    backgrounds = {c: cv2.imread(str(config.OUT_DIR / "calibration" / f"{a.seq}_cam{c:02d}_bg.png")) for c in a.cams}
    if any(v is None for v in backgrounds.values()):
        raise SystemExit("Arka plan yok. Önce: python -m cafe.tools.calib_assist background --seq "
                         f"{a.seq} --cams {' '.join(map(str, a.cams))}")
    frames = {c: sorted((config.DATA_DIR / a.seq / f"cam{c:02d}" / "frames").glob("*.jpg")) for c in a.cams}
    size = backgrounds[a.cams[0]].shape[1::-1]
    load(out, a.seq, size)  # farklı sekansın dosyasıysa başlamadan dur
    handler = make_handler(a.seq, a.cams, size, out, backgrounds, frames)
    ThreadingHTTPServer.allow_reuse_address = False  # Windows'ta açıkken başka bir sunucunun portunu paylaşabiliyor
    for port in range(a.port, a.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("Boş port bulunamadı")
    url = f"http://127.0.0.1:{port}/"
    print(f"Landmark aracı: {url}  (kapatmak için Ctrl+C)  -> {out}", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
