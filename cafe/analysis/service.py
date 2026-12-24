"""Analiz servisi: canlı oturumu yürütür, dashboard'un isteklerini yerel bağlantıdan yanıtlar.

    Dashboard kendisi başlatır: python -m cafe.analysis.service

Anahtar standart girdinin ilk satırından okunur, dinlenen port "READY <port>" satırıyla bildirilir. İlk bağlantı
dashboard'un yaşam bağıdır: koptuğunda (dashboard kapandı) servis de kapanır."""
import os
import sys
import threading
import traceback
from multiprocessing.connection import Listener

from cafe.core.process import full_speed


class Service:
    def __init__(self):
        self.lock, self.live = threading.Lock(), None

    def start(self, clip, ids):
        from cafe.analysis.session import Session  # burada: torch'u kimlik alt süreci de yüklemesin
        with self.lock:
            if self.live is not None:
                self.live.stop()
            self.live = Session(clip, ids)
            self.live.start()
            return self.live.info()

    def stop(self):
        if self.live is not None:
            self.live.stop()
            self.live.run.status = "stopped"
        return {"status": "stopped"}

    def pause(self, on):
        if self.live is not None:
            self.live.pause(on)
        return self.info()

    def info(self):
        return self.live.info() if self.live else {"status": "idle"}

    def next(self, after):
        """after sürümünden sonraki (durum, JPEG); yeni kare yoksa kısa süre bekler ve JPEG'siz döner."""
        live = self.live
        if live is None:
            return {"status": "idle"}, None
        run = live.run
        version, jpeg, state = live.broadcast.wait(after)
        if version <= after or state is None:
            jpeg = None
        status = run.status if run.status in ("error", "stopped") or not state else state["status"]
        return {**(state if jpeg else {"processed": run.processed, "total": len(live.times)}), "version": version,
                "status": status, "error": run.error, "lag_frames": run.lag, "paused": run.paused.is_set(),
                "session": live.saved, "final": live.final}, jpeg


CALLS = ("start", "stop", "pause", "info", "next")


def answer(service, connection):
    with connection:
        try:
            name, args = connection.recv()
            if name not in CALLS:
                raise ValueError(f"bilinmeyen istek: {name}")
            reply = True, getattr(service, name)(*args)
        except EOFError:
            return
        except Exception:  # noqa: BLE001
            reply = False, traceback.format_exc()
        try:
            connection.send(reply)
        except OSError:
            pass


def accept(service, listener):
    while True:
        try:
            connection = listener.accept()
        except Exception:  # noqa: BLE001
            continue
        threading.Thread(target=answer, args=(service, connection), daemon=True).start()


def main():
    full_speed()
    key = bytes.fromhex(sys.stdin.readline().strip())
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)  # Windows'ta okunan stdin, torch'un yüklenmesini kilitliyor
    service = Service()
    listener = Listener(("127.0.0.1", 0), backlog=16, authkey=key)
    print(f"READY {listener.address[1]}", flush=True)
    lifeline = listener.accept()
    threading.Thread(target=accept, args=(service, listener), daemon=True).start()
    try:
        lifeline.recv()
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    if service.live is not None:
        service.live.stop()
    os._exit(0)


if __name__ == "__main__":
    main()
