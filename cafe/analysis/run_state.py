"""Oturumun parçaları arasında paylaşılan durum: ilerleme, durdurma / duraklatma ve kare kayıtları."""
import threading
import time
from collections import defaultdict, deque

from cafe import config

COLS = ["frame", "time_sec", "camera", "local_id", "global_id", "local_table", "shared_table", "posture", "zone",
        "x1", "y1", "x2", "y2"]


class RunState:
    def __init__(self):
        self.status, self.error = "starting", None
        self.processed, self.emitted = 0, 0
        self.stop_event, self.paused = threading.Event(), threading.Event()
        self.timing = defaultdict(float)
        self.recent = deque(maxlen=50)
        self.lag = round(config.LIVE_LAG_SEC * config.FPS)
        self.window = round(config.LIVE_WINDOW_SEC * config.FPS)

    def wait_if_paused(self):
        while self.paused.is_set() and not self.stop_event.is_set():
            time.sleep(.05)

    def rate(self):
        """Son karelerin işlenme hızı (kare/sn, kamera başına)."""
        r = list(self.recent)
        return round((len(r) - 1) / (r[-1] - r[0]), 1) if len(r) > 5 and r[-1] > r[0] else None


class FrameLog:
    """Takibin yazdığı, kararların ve yayının okuduğu kayıtlar."""

    def __init__(self):
        self.rows, self.row_start = [], {}
        self.row_staff = []
        self.keypoints, self.entries = {}, {}
        self.panes = {}
