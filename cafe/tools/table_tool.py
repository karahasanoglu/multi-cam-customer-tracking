"""Dört kamerada masa köşelerini ve ortak masa numaralarını tarayıcıda işaretleme aracı.

Her ortak masa için her kamerada 4 masa üstü köşesi aynı fiziksel sırayla işaretlenir. Masa homografisi bu köşelerden
kurulacağı için köşe 1, her kamerada masanın aynı fiziksel köşesi olmalıdır.

Görüntüler: kare 0 kameranın medyan arka planıdır (kişiler çoğunlukla silinir, uzun oturanlar kalabilir). Diğer
karelerde, tek kamera takibinin kişi kutuları (outputs/pose_tracking_lstm/<seq>_camXX/tracks.csv) tarayıcıya gönderilir;
araç seçili masanın köşelerinin en az kapandığı kareyi bunlarla bulur.

Başlangıç: scenes/<mekân>/<seq>/table_corners.json varsa o; yoksa her kameranın zones.json masa poligonları,
scenes/<mekân>/<seq>/tables.json ortak numaralarıyla.

    python -m cafe.tools.table_tool --seq D_s01 --cams 13 14 15 16
"""
import argparse
import csv
import json
import os
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from cafe import config
from cafe.tracking.zones import validate

PAGE = Path(__file__).with_name("table_tool.html")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seq", default="D_s01")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8790)), help="doluysa sonraki boş port")
    p.add_argument("--no-browser", action="store_true")
    return p.parse_args()


class Session:
    def __init__(self, seq, cams):
        self.seq, self.cams = seq, list(cams)
        self.dirs = {c: config.DATA_DIR / seq / f"cam{c:02d}" for c in self.cams}
        for c, d in self.dirs.items():
            if not (d / "frames").is_dir():
                raise SystemExit(f"Kare klasörü yok: {d / 'frames'}")
        self.frames = {c: len(list((d / "frames").glob("*.jpg"))) for c, d in self.dirs.items()}
        self.sizes = {c: list(cv2.imread(str(d / "frames" / "000001.jpg")).shape[1::-1]) for c, d in self.dirs.items()}
        self.output = config.seq_config(seq, "table_corners")
        self.output.parent.mkdir(parents=True, exist_ok=True)

    def background(self, cam):
        """Her 10. karenin medyanı; outputs/calibration altında saklanır (calib_assist.py ile aynı dosya)."""
        path = config.OUT_DIR / "calibration" / f"{self.seq}_cam{cam:02d}_bg.png"
        if not path.exists():
            paths = sorted((self.dirs[cam] / "frames").glob("*.jpg"))[::10]
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), np.median(np.stack([cv2.imread(str(p)) for p in paths]), axis=0).astype(np.uint8))
        return path

    def boxes(self, cam):
        """{kare: [[x1, y1, x2, y2], ...]} tek kamera takibinden, yoksa çok kameralı çıktıdan; ikisi de yoksa boş."""
        path = config.OUT_DIR / "pose_tracking_lstm" / f"{self.seq}_cam{cam:02d}" / "tracks.csv"
        multicam = sorted((config.OUT_DIR / "multicam").glob(f"{self.seq}_*cam{cam:02d}*/tracks.csv"))
        if not path.exists() and multicam:
            path = multicam[0]
        out = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if "camera" in r and int(r["camera"]) != cam:
                        continue
                    out.setdefault(int(r["frame"]), []).append([round(float(r[k])) for k in ("x1", "y1", "x2", "y2")])
        return out

    def initial(self):
        if self.output.exists():
            return json.loads(self.output.read_text(encoding="utf-8"))
        shared = {}
        mapping = config.seq_config(self.seq, "tables")
        if mapping.exists():
            raw = json.loads(mapping.read_text(encoding="utf-8"))
            shared = {int(c): {int(k): int(v) for k, v in m.items()} for c, m in raw.items() if c.isdigit()}
        tables = {}
        for c, d in self.dirs.items():
            path = config.zones_path(self.seq, c)
            if not path.exists():
                continue
            zones = validate(json.loads(path.read_text(encoding="utf-8")), self.sizes[c], legacy=True)["zones"]
            for z in zones:
                if z["type"] != "table":
                    continue
                gid = shared.get(c, {}).get(z["id"], 100 + z["id"])   # eşlemesi olmayan masa: 100+yerel numara
                tables.setdefault(str(gid), {})[str(c)] = {"frame": 0, "corners": [[float(x), float(y)] for x, y in z["points"]]}
        return {"sequence": self.seq, "cameras": self.cams, "tables": tables}

    def check(self, data):
        if data.get("sequence") != self.seq or data.get("cameras") != self.cams:
            raise ValueError("Sekans veya kamera listesi uyuşmuyor")
        for gid, views in data["tables"].items():
            if not gid.isdigit() or int(gid) <= 0:
                raise ValueError(f"Geçersiz ortak masa numarası: {gid}")
            for cam, view in views.items():
                c = int(cam)
                if c not in self.sizes:
                    raise ValueError(f"Bilinmeyen kamera: {cam}")
                pts = np.asarray(view["corners"], dtype=float)
                if len(pts) == 0:
                    continue
                w, h = self.sizes[c]
                if (pts.shape != (4, 2) or not np.isfinite(pts).all()
                        or np.any(pts < 0) or np.any(pts[:, 0] >= w) or np.any(pts[:, 1] >= h)):
                    raise ValueError(f"Masa {gid}, cam{cam}: 4 köşe görüntü içinde olmalı")
                if not 0 <= int(view.get("frame", 0)) <= self.frames[c]:
                    raise ValueError(f"Masa {gid}, cam{cam}: geçersiz kare")


def make_handler(session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, ctype="application/json", code=200):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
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
                return self.send({"sequence": session.seq, "cameras": session.cams, "sizes": session.sizes,
                                  "frames": session.frames, "output": str(session.output.relative_to(config.ROOT)),
                                  "boxes": {c: session.boxes(c) for c in session.cams}, "data": session.initial()})
            if url.path == "/frame":
                try:
                    cam, frame = int(q["cam"][0]), int(q["frame"][0])
                except (KeyError, ValueError):
                    return self.send({"error": "geçersiz istek"}, code=400)
                if cam not in session.dirs or not 0 <= frame <= session.frames[cam]:
                    return self.send({"error": "bulunamadı"}, code=404)
                path = session.background(cam) if frame == 0 else session.dirs[cam] / "frames" / f"{frame:06d}.jpg"
                return self.send(path.read_bytes(), "image/png" if frame == 0 else "image/jpeg")
            self.send({"error": "bulunamadı"}, code=404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                return self.send({"error": "bulunamadı"}, code=404)
            tmp_path = None
            try:
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                session.check(data)
                data["note"] = ("Ortak masa numarası -> kamera -> 4 masa üstü köşesi (kaynak pikseli). Köşe sırası her "
                                "kamerada aynı fiziksel köşelerden başlar. frame 0 = medyan arka plan.")
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=session.output.parent,
                                                 delete=False) as out:
                    tmp_path = Path(out.name)
                    json.dump(data, out, indent=1, ensure_ascii=False)
                tmp_path.replace(session.output)
                tmp_path = None
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                return self.send({"error": str(exc)}, code=400)
            self.send({"ok": True, "path": str(session.output.relative_to(config.ROOT))})

    return Handler


def main():
    args = parse_args()
    session = Session(args.seq, args.cams)
    ThreadingHTTPServer.allow_reuse_address = False  # Windows'ta açık bir portu paylaşmasın
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
            break
        except OSError:
            continue
    else:
        raise SystemExit("Boş port bulunamadı")
    url = f"http://127.0.0.1:{port}/"
    print(f"Masa köşesi aracı: {url}  (kapatmak için Ctrl+C)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
