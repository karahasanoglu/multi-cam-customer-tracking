"""Dashboard servisi: arayüz, kaydedilmiş oturumlar ve analiz servisine iletilen canlı istekler."""
import argparse
import json
import os
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from cafe import config
from cafe.core import clips
from cafe.core.multicam import live_tracker
from cafe.core.process import full_speed
from cafe.core.results import plan
from cafe.core.video import frame_path, source_times
from cafe.dashboard import sessions
from cafe.dashboard.analysis_client import AnalysisClient, ServiceError

STATIC = Path(__file__).parent / "static"
ID_METHODS = ("window", "direct")
ANALYSIS = AnalysisClient()
OPTIONS = {"table_model": False}
PREVIEWS, DURATIONS, PLANS = {}, {}, {}


def clip_list():
    out = []
    for c in clips.clips():
        if not frame_path(c["seq"], c["cams"][0], 1).is_file():
            continue
        cid = clips.run_dir(c).name
        venue = clips.venue_of(c["seq"])
        if cid not in DURATIONS:
            DURATIONS[cid] = round((source_times(c["seq"]) or [0])[-1] + 1 / config.FPS, 1)
        out.append({"id": cid, "seq": c["seq"], "cams": c["cams"], "venue": venue, "venue_name": clips.venue_name(venue),
                    "name": clips.clip_name(c["seq"]), "duration": DURATIONS[cid], "overrides": c.get("overrides", {})})
    return out


def floor_plan(clip):
    if clip["seq"] not in PLANS:
        sizes = {c: list(cv2.imread(str(frame_path(clip["seq"], c, 1))).shape[1::-1]) for c in clip["cams"]}
        PLANS[clip["seq"]] = plan.geometry(clip["seq"], clip["cams"], sizes)
    return PLANS[clip["seq"]]


def settings():
    return [
        ["Models", [["Person pose", config.POSE_MODEL.stem], ["Appearance (Re-ID)", config.REID_MODEL.stem],
                    ["Group activity", config.GAD_MODEL.stem], ["Input size", f"{config.IMGSZ} px"],
                    ["Pose confidence threshold", config.POSE_CONF]]],
        ["Live analysis", [["Source frame rate", f"{config.FPS:.1f} FPS"],
                           ["Decision window", f"{config.LIVE_WINDOW_SEC:.0f} s"],
                           ["Cameras processed together", "Yes" if config.BATCH_CAMERAS else "No"]]],
        ["Tracking", [["Frames an ID waits before it is shown", live_tracker.LOOK], ["Frames needed to accept a new ID", live_tracker.HOLD],
                      ["People remembered per session", live_tracker.MAX_PEOPLE]]],
        ["Tables and queue", [["Table outlines", "Table model, at session start" if OPTIONS["table_model"] else "Hand-drawn"],
                              ["Table counted as free after", f"{config.TABLE_EMPTY_SEC:g} s"], ["Shortest sitting counted", "5 s"],
                              ["Shortest wait counted", f"{config.QUEUE_MIN_SEC:g} s"],
                              ["Shortest activity segment", f"{config.ACT_MIN_SEC:g} s"]]],
    ]


def preview(clip, cam):
    key = clip["seq"], cam
    if key not in PREVIEWS:
        img = cv2.imread(str(frame_path(*key, 1)), cv2.IMREAD_REDUCED_COLOR_2)
        PREVIEWS[key] = b"" if img is None else cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
    return PREVIEWS[key]


class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        rel = urlparse(path).path.lstrip("/") or "index.html"
        root = sessions.ROOT if rel.startswith("sessions/") else STATIC
        target = (sessions.ROOT.parent / rel if root is sessions.ROOT else STATIC / rel).resolve()
        return str(target if target.is_relative_to(root.resolve()) else STATIC / "-")

    def _json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/api/clips":
            return self._json(clip_list())
        if url.path == "/api/sessions":
            return self._json(sessions.listing())
        if url.path == "/api/plan":
            clip = next((c for c in clip_list() if c["id"] == q.get("id")), None)
            return self._json(floor_plan(clip) if clip else {"error": "unknown clip"}, 200 if clip else 404)
        if url.path == "/api/settings":
            return self._json(settings())
        if url.path == "/api/preview":
            clip = next((c for c in clip_list() if c["id"] == q.get("id") and q.get("cam") in map(str, c["cams"])), None)
            image = preview(clip, int(q["cam"])) if clip else b""
            return self._bytes(image, "image/jpeg") if image else self._json({"error": "no image"}, 404)
        if url.path == "/api/live/start":
            clip = next((c for c in clip_list() if c["id"] == q.get("id")), None)
            if clip is None:
                return self._json({"error": "unknown clip"}, 404)
            method = q.get("ids", ID_METHODS[0])
            if method not in ID_METHODS:
                return self._json({"error": "unknown tracking method"}, 400)
            try:
                return self._json(ANALYSIS.start(clip, method, OPTIONS["table_model"]))
            except ServiceError as exc:
                return self._json({"status": "error", "error": str(exc)}, 500)
        if url.path == "/api/live/stop":
            ANALYSIS.request("stop")
            return self._json({"status": "stopped"})
        if url.path == "/api/live/info":
            return self._json(ANALYSIS.request("info"))
        if url.path == "/api/live/pause":
            return self._json(ANALYSIS.request("pause", q.get("on") == "1"))
        if url.path == "/api/live/next":
            after = q.get("after", "-1")
            if not re.fullmatch(r"-?\d+", after):
                return self._json({"error": "bad version"}, 400)
            return self._next(int(after))
        return self._json({"error": "not found"}, 404)

    def _next(self, after):
        state, jpeg = ANALYSIS.next(after)
        head = json.dumps(state, ensure_ascii=False).encode("utf-8")
        try:
            self._bytes(len(head).to_bytes(4, "big") + head + (jpeg or b""), "application/octet-stream")
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass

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


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8800)
    p.add_argument("--table", action="store_true",
                   help="oturum başında masa çizimlerini masa modelinden çıkarır (varsayılan: elle çizilen masalar)")
    a = p.parse_args()
    if a.table and not config.TABLE_MODEL.is_file():
        p.error(f"masa modeli bulunamadı: {config.TABLE_MODEL}")
    OPTIONS["table_model"] = a.table
    full_speed()
    server = Server(("127.0.0.1", a.port), Handler)
    sessions.clear()
    missing = [c["seq"] for c in clips.clips() if not frame_path(c["seq"], c["cams"][0], 1).is_file()]
    if missing:
        print(f"Kareleri bulunamayan klipler: {', '.join(missing)} ({config.CLIPS_DIR})", flush=True)
    print(f"http://127.0.0.1:{a.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        ANALYSIS.close()


if __name__ == "__main__":
    main()
