"""Dashboard sunucusu (yerel): arayüz (cafe/dashboard/static), kesin sonuçlar (outputs/dashboard) ve canlı işleme
(cafe/dashboard/live.py). Videoda ileri-geri sarma için HTTP Range isteklerini destekler.

    python -m cafe.dashboard.serve [--port 8800]

API: /api/clips, /api/live/start?id=<kesit>, /api/live/stop, /api/live/info, /api/live/state, /api/live/stream.mjpg
"""
import argparse
import json
import os
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from cafe.dashboard import prepare
from cafe.dashboard.build import OUT, STATIC

LOCK = threading.Lock()
SESSION = {"live": None}
VENUES = {"A": "Mekân A", "B": "Mekân B", "C": "Mekân C", "D": "Mekân D", "E": "Mekân E", "F": "Mekân F"}


def clip_list():
    out = []
    for c in prepare.clips():
        cid = prepare.run_dir(c).name
        venue = c["seq"].split("_")[0]
        out.append({"id": cid, "seq": c["seq"], "cams": c["cams"], "venue": venue, "venue_name": VENUES.get(venue, venue),
                    "has_results": (OUT / "clips" / cid / "data.json").is_file()})
    return out


class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        rel = urlparse(path).path.lstrip("/") or "index.html"
        own = STATIC / rel
        return str(own if own.is_file() else OUT / rel)

    def _json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        live = SESSION["live"]
        if url.path == "/api/clips":
            return self._json(clip_list())
        if url.path == "/api/live/start":
            clip = next((c for c in clip_list() if c["id"] == q.get("id")), None)
            if clip is None:
                return self._json({"error": "bilinmeyen kesit"}, 404)
            from cafe.dashboard.live import Session
            with LOCK:
                if live is not None:
                    live.stop()
                SESSION["live"] = live = Session(clip)
                live.start()
            return self._json(live.info())
        if url.path == "/api/live/stop":
            if live is not None:
                live.stop()
                live.status = "stopped"
            return self._json({"status": "stopped"})
        if url.path == "/api/live/info":
            return self._json(live.info() if live else {"status": "idle"})
        if url.path == "/api/live/state":
            if live is None:
                return self._json({"status": "idle"})
            _, _, state = live.snapshot()
            return self._json(state or {"status": live.status, "processed": live.processed, "total": live.total,
                                        "error": live.error, "lag_frames": live.lag})
        if url.path == "/api/live/stream.mjpg":
            return self._stream(live)
        return self._json({"error": "yok"}, 404)

    def _stream(self, live):
        if live is None:
            return self._json({"error": "canlı oturum yok"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        seen = -1
        try:
            while SESSION["live"] is live and not live.stop_event.is_set():
                with live.cond:
                    live.cond.wait_for(lambda: live.version != seen or live.stop_event.is_set(), timeout=2)
                    version, jpeg = live.version, live.jpeg
                if version == seen or jpeg is None:
                    if live.status in ("finished", "error"):
                        break
                    continue
                seen = version
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                self.wfile.flush()
                if live.status in ("finished", "error"):
                    break
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass

    # Range desteği (video sarma)
    def send_head(self):
        match = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        path = self.translate_path(self.path)
        if not match or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        start = int(match[1]) if match[1] else max(0, size - int(match[2] or 0))
        end = min(int(match[2]) if match[1] and match[2] else size - 1, size - 1)
        if start >= size:
            self.send_error(416)
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        try:
            if remaining is None:
                return super().copyfile(source, outputfile)
            while remaining > 0:
                chunk = source.read(min(1 << 16, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        finally:
            self._remaining = None

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8800)
    a = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    server.daemon_threads = True
    print(f"http://127.0.0.1:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
