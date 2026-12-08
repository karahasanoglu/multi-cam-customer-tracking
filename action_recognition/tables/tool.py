"""Görüş dönemi başına masa, kasa ve kuyruk bölgesi poligonlarını tarayıcıda çizme aracı.

Önce prepare.py çalışmış olmalı (data/tables/segments.json ve kareler). Her dönemde arka plan medyanı ya da
dönemin klip kareleri gösterilir; masa üstleri poligon olarak çizilir. Koordinatlar [0, 1] aralığında normalize
saklanır (görüntü boyutundan bağımsız).

Çıktı: action_recognition/tables/annotations.json
    {"cam05_s0": {"cam": 5, "clips": [...], "done": true, "tables": [[[x, y], ...], ...], "counter": [...],
                  "queue_zone": [...]}, ...}

    python action_recognition/tables/tool.py
"""
import argparse
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "data" / "tables"
OUTPUT = HERE / "annotations.json"


def load_annotations():
    return json.load(open(OUTPUT, encoding="utf-8")) if OUTPUT.exists() else {}


def save_annotations(ann, segments):
    clips = {s["id"]: s for s in segments}
    out = {}
    for sid, a in ann.items():
        if not a.get("counter") and a.get("queue"):  # aracın eski sürümünde kasa katmanının adı "queue"ydu
            a["counter"] = a["queue"]
        if sid in clips:
            out[sid] = {"cam": clips[sid]["cam"], "clips": clips[sid]["clips"], "done": bool(a.get("done")),
                        **{k: [[[round(x, 5), round(y, 5)] for x, y in poly] for poly in a.get(k, [])]
                           for k in ("tables", "counter", "queue_zone")}}
    tmp = OUTPUT.with_suffix(".tmp")
    json.dump(out, open(tmp, "w", encoding="utf-8"), indent=1)
    os.replace(tmp, OUTPUT)
    return out


def make_handler(meta):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if ctype.startswith("image/") else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.send(HERE.joinpath("tool.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                body = {"meta": meta, "annotations": load_annotations()}
                self.send(json.dumps(body).encode(), "application/json")
            elif path.startswith("/frames/"):
                f = DATA / "frames" / Path(path).name
                if f.suffix == ".jpg" and f.exists():
                    self.send(f.read_bytes(), "image/jpeg")
                else:
                    self.send(b"yok", "text/plain", 404)
            else:
                self.send(b"yok", "text/plain", 404)

        def do_POST(self):
            if self.path != "/api/save":
                return self.send(b"yok", "text/plain", 404)
            ann = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            saved = save_annotations(ann, meta["segments"])
            self.send(json.dumps({"ok": True, "n": len(saved)}).encode(), "application/json")

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8795)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    seg_path = DATA / "segments.json"
    if not seg_path.exists():
        raise SystemExit(f"{seg_path} yok: önce tables/prepare.py çalıştırın")
    meta = json.load(open(seg_path, encoding="utf-8"))
    for port in range(a.port, a.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(meta))
            break
        except OSError:
            continue
    else:
        raise SystemExit("boş port yok")
    url = f"http://127.0.0.1:{port}/"
    print(f"{len(meta['segments'])} dönem, çıktı {OUTPUT}\n{url}  (Ctrl+C ile kapat)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
