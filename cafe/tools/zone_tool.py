import argparse
import csv
import json
import os
import tempfile
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from cafe.tracking.zones import validate
from cafe import config

SEQ_DIR = config.DATA_DIR
OUT_DIR = config.OUT_DIR
PAGE = Path(__file__).with_name("zone_tool.html")


def parse_args():
    parser = argparse.ArgumentParser(description="Masa / kasa / personel / sıra / ayna alanlarını tarayıcıda etiketleme")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8780)),
                        help="doluysa sonraki boş port kullanılır")
    parser.add_argument("--no-browser", action="store_true", help="tarayıcıyı otomatik açma")
    return parser.parse_args()


def cam_dirs():
    """(sekans, kamera) -> klasör; sadece bu klasörlere erişilir."""
    return {(s.name, int(c.name[3:])): c for s in sorted(SEQ_DIR.iterdir()) for c in sorted(s.glob("cam*"))}


def clearest_frame(seq, cam, n_frames):
    """En az kişinin takip edildiği kare (outputs'taki tracks.csv'den); yoksa ilk kare. Pipeline track'leri birkaç kare
    sonra çizdiği için ilk kareler boş görünür, onlar atlanır."""
    tracks = OUT_DIR / "pose_tracking_lstm" / f"{seq}_cam{cam:02d}" / "tracks.csv"
    if not tracks.exists() or n_frames <= 0:
        return 1
    with open(tracks, encoding="utf-8") as f:
        counts = Counter(int(r["frame"]) for r in csv.DictReader(f))
    first = min(counts, default=1)
    if first > n_frames:
        return 1
    return min(range(first, n_frames + 1), key=lambda f: (counts[f], f))


def zone_file(cam_dir):
    """Kamera klasörünün (data/cafe_rt/sequences/<seq>/camXX) bölge dosyası: scenes/<mekân>/<seq>/camXX/zones.json."""
    return config.zones_path(cam_dir.parent.name, int(cam_dir.name[3:]))


def load_zones(cam_dir):
    path = zone_file(cam_dir)
    return validate(json.loads(path.read_text(encoding="utf-8")), legacy=True) if path.exists() else {}


def make_handler(dirs):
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

        def target(self, query):
            q = parse_qs(query)
            try:
                return dirs.get((q["seq"][0], int(q["cam"][0])))
            except (KeyError, ValueError):
                return None

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/items":
                items = []
                for (seq, cam), d in dirs.items():
                    saved = load_zones(d)
                    n = len(list((d / "frames").glob("*.jpg")))
                    items.append({"seq": seq, "cam": cam, "frames": n, "clearest": clearest_frame(seq, cam, n),
                                  "zones": len(saved.get("zones", [])), "done": saved.get("done", False)})
                return self.send(items)
            d = self.target(url.query)
            if d is None:
                return self.send({"error": "bulunamadı"}, code=404)
            if url.path == "/api/zones":
                return self.send(load_zones(d))
            if url.path == "/frame":
                frame = int(parse_qs(url.query).get("frame", ["1"])[0])
                path = d / "frames" / f"{frame:06d}.jpg"
                if path.exists():
                    return self.send(path.read_bytes(), "image/jpeg")
            self.send({"error": "bulunamadı"}, code=404)

        def do_POST(self):
            url = urlparse(self.path)
            d = self.target(url.query)
            if url.path != "/api/zones" or d is None:
                return self.send({"error": "bulunamadı"}, code=404)
            tmp_path = None
            try:
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                validate(data, previous=load_zones(d).get("zones", []))
                zone_file(d).parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=zone_file(d).parent,
                                                 delete=False) as output:
                    tmp_path = Path(output.name)
                    json.dump(data, output, indent=1)
                tmp_path.replace(zone_file(d))
                tmp_path = None
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                return self.send({"error": str(exc)}, code=400)
            self.send({"ok": True})

    return Handler


def main():
    args = parse_args()
    handler_cls = make_handler(cam_dirs())
    ThreadingHTTPServer.allow_reuse_address = False  # Windows'ta açıkken başka bir sunucunun portunu paylaşabiliyor
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
            break
        except OSError:
            continue
    else:
        raise SystemExit("Boş port bulunamadı")
    url = f"http://127.0.0.1:{port}/"
    print(f"Etiketleme aracı: {url}  (kapatmak için Ctrl+C)")
    if not args.no_browser:
        webbrowser.open(url)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
