"""Ekrandaki numaraları veren kimlik süreciyle bağlantı."""
import multiprocessing as mp
import queue
import threading

from cafe.analysis import live_direct
from cafe.core.multicam import windowed_ids

METHODS = ("window", "direct")


class IdLink:
    def __init__(self, method, clip, run, log, on_error):
        if method not in METHODS:
            raise ValueError(f"bilinmeyen kimlik yöntemi: {method}")
        self.method, self.clip, self.run, self.log, self.on_error = method, clip, run, log, on_error
        self.direct = method == "direct"
        self.view = (live_direct.DirectView(fixes=live_direct.load_fixes(clip["seq"])) if self.direct
                     else windowed_ids.IdView())
        self.lock, self.behind, self.process = threading.Lock(), 0, None

    def start(self, sizes, registered):
        """registered: mekânın personel kaydı var mı."""
        if self.direct:
            self.view.registered = registered
        ctx = mp.get_context("spawn")
        self.inbox, self.outbox = ctx.Queue(), ctx.Queue()
        self.inbox.cancel_join_thread()
        self.process = ctx.Process(target=live_direct.worker if self.direct else windowed_ids.worker, daemon=True,
                                   args=(self.inbox, self.outbox, self.clip["seq"], list(self.clip["cams"]), sizes,
                                         self.clip.get("overrides", {})))
        self.process.start()
        threading.Thread(target=self._receive, daemon=True).start()

    def send(self, message):
        self.inbox.put(message)

    def close(self):
        """Oturum bitti: kuyruğun iş parçacığı kapanır (gönderilmiş mesajlar yine de iletilir)."""
        if self.process is not None:
            self.inbox.close()

    def terminate(self):
        if self.process is not None and self.process.is_alive():
            self.process.terminate()

    def numbered(self):
        """Numaraları belli olan son kare."""
        return min(self.run.processed, self.view.frame) if self.direct else self.run.processed

    def fixed(self):
        """Ekrana çizilecek numaraları kesinleşen son kare."""
        return self.view.fixed if self.direct else self.run.processed

    def _receive(self):
        while not self.run.stop_event.is_set():
            try:
                message = self.outbox.get(timeout=.5)
            except queue.Empty:
                continue
            if message[0] == "error":
                return self.on_error(message[1])
            if message[0] == "direct":
                self._direct(*message[1:])
            elif message[0] == "ids":
                self._window(*message[1:])

    def _direct(self, frames, fixed, alias, known, seconds):
        log = self.log
        with self.lock:
            self.view.known = set(known)
            for frame, numbers in frames:
                start = log.row_start[frame]
                end = start + len(numbers)
                self.view.update(frame, numbers, alias, log.row_staff[start:end], [r[2] for r in log.rows[start:end]])
            for frame, numbers in fixed:
                self.view.fix(frame, log.row_start[frame], numbers)
        if frames and self.view.frame > self.run.lag:
            self.behind = max(self.behind, self.run.processed - self.view.frame)
        self.run.timing["ids"] += seconds

    def _window(self, offset, n, frame, ids, staff_ids, seconds):
        rows = self.log.rows[offset:offset + n]
        with self.lock:
            self.view.update(offset, [(r[2], r[3]) for r in rows], [r[4] for r in rows], ids, staff_ids, frame)
        self.run.timing["ids"] += seconds

    def info(self):
        return {"method": self.method, "behind": self.behind, "rounds": self.view.rounds, "frame": self.view.frame}
