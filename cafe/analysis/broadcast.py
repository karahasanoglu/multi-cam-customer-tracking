"""Hazır kareleri kaynak hızında yayınlar; son kare ve sürümü bekleyen istemciler buradan okur."""
import queue
import threading
import time


class Broadcaster:
    def __init__(self, run, times):
        self.run, self.times = run, times
        self.cond = threading.Condition()
        self.jpeg, self.state, self.version = None, None, 0
        self.out = queue.Queue(maxsize=run.lag * 3)

    def start(self):
        threading.Thread(target=self._pace, daemon=True).start()

    def put(self, item):
        while not self.run.stop_event.is_set():
            try:
                return self.out.put(item, timeout=.5)
            except queue.Full:
                continue

    def finish(self):
        self.out.put(None)

    def wake(self):
        with self.cond:
            self.cond.notify_all()

    def snapshot(self):
        with self.cond:
            return self.version, self.jpeg, self.state

    def wait(self, after, timeout=.5):
        """after sürümünden yeni kareyi en çok timeout sn bekler."""
        with self.cond:
            self.cond.wait_for(lambda: self.version > after or self.run.stop_event.is_set(), timeout=timeout)
            return self.version, self.jpeg, self.state

    def _pace(self):
        run, clock = self.run, None
        while not run.stop_event.is_set():
            try:
                item = self.out.get(timeout=.5)
            except queue.Empty:
                continue
            if item is None:
                if run.status != "error":
                    run.status = "finished"
                with self.cond:
                    self.version += 1
                    if self.state:
                        self.state = {**self.state, "status": run.status}
                    self.cond.notify_all()
                return
            run.wait_if_paused()
            now, jpeg, state = item
            if clock is None:
                clock = time.monotonic() - now
            wait = clock + now - time.monotonic()
            if wait > 0:
                run.stop_event.wait(wait)
            else:
                clock -= wait
            state["status"] = run.status
            state["lag"] = round(max(0., self.times[max(run.processed, 1) - 1] - now), 1)
            state["fps"] = run.rate()
            with self.cond:
                self.jpeg, self.state = jpeg, state
                self.version += 1
                self.cond.notify_all()
