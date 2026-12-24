"""Analiz servisini başlatır ve ona istek gönderir; analiz kodunu import etmez."""
import secrets
import subprocess
import sys
import threading
from multiprocessing.connection import Client

from cafe import config

LOST = "The analysis service stopped unexpectedly; start the analysis again."


class ServiceError(RuntimeError):
    pass


class AnalysisClient:
    def __init__(self):
        self.lock, self.process, self.port = threading.Lock(), None, None
        self.key, self.lifeline = None, None

    def _launch(self):
        self.key = secrets.token_bytes(32)
        self.process = subprocess.Popen([sys.executable, "-m", "cafe.analysis.service"], cwd=config.ROOT, text=True,
                                        encoding="utf-8", errors="replace", stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.process.stdin.write(self.key.hex() + "\n")
        self.process.stdin.close()
        for line in self.process.stdout:
            if line.startswith("READY "):
                self.port = int(line.split()[1])
                self.lifeline = self._connect()
                threading.Thread(target=self._relay, args=(self.process.stdout,), daemon=True).start()
                return
        self.process.wait()
        raise ServiceError(LOST)

    def _connect(self):
        return Client(("127.0.0.1", self.port), authkey=self.key)

    @staticmethod
    def _relay(stream):
        for line in stream:
            print(line, end="", flush=True)

    def _call(self, name, *args):
        try:
            with self._connect() as connection:
                connection.send((name, args))
                ok, value = connection.recv()
        except (OSError, EOFError) as exc:
            raise ServiceError(LOST) from exc
        if not ok:
            raise ServiceError(value)
        return value

    def running(self):
        return self.process is not None and self.process.poll() is None

    def start(self, clip, ids):
        with self.lock:
            if not self.running():
                self._launch()
        return self._call("start", clip, ids)

    def request(self, name, *args):
        """Servis hiç başlatılmadıysa "idle", çöktüyse "error" durumu."""
        if self.process is None or self.port is None:
            return {"status": "idle"}
        try:
            return self._call(name, *args)
        except ServiceError as exc:
            return {"status": "error", "error": str(exc)}

    def next(self, after):
        reply = self.request("next", after)
        return reply if isinstance(reply, tuple) else (reply, None)

    def close(self):
        if self.running():
            self.lifeline.close()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
