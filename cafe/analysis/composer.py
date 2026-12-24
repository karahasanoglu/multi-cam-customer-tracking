"""Yayınlanacak karenin görüntüsü ve durumu: kutular, masalar, kişiler, uyarılar."""
import time
from collections import defaultdict, deque

import cv2

from cafe import config
from cafe.core.results.build import KINDS
from cafe.core.video import compose_panes

PANE = (768, 432)
JPEG_QUALITY = 78
PERSON_MEMORY_SEC = 2.0  # kişi bu kadar görünmezse listeden düşer
STAFF_KIND = 3
LOG_HEADER = ("frame", "source_sec", "camera", "local_id", "raw_id", "display_id", "id_source", "is_staff",
              "processed_frame", "id_round", "id_last_frame", "tracker_id")


class FrameComposer:
    def __init__(self, clip, times, duration, run, log, link):
        self.clip, self.cams, self.times, self.duration = clip, list(clip["cams"]), times, duration
        self.run, self.log, self.link = run, log, link
        self.table_last, self.table_full, self.table_since = {}, {}, {}
        self.person = {}                    # numara -> [durum, masa, başlangıç sn, son görülme sn]
        self.alerts, self.alert_id = deque(maxlen=30), 0
        self.seen_ids = set()
        self.shown, self.table_rows = [], []  # (satır sırası, numara); (kare, masa, aktivite, olasılık)
        self.shown_staff = defaultdict(lambda: [0, 0])  # numara -> gösterilen [müşteri, personel] kutusu

    def setup(self, sizes, all_tables, decisions, video, id_writer):
        self.sizes, self.all_tables, self.decisions = sizes, all_tables, decisions
        self.video, self.id_writer = video, id_writer

    def compose(self, f):
        """Dönüş: (kaynak zamanı, JPEG, durum)."""
        t0 = time.perf_counter()
        now = self.times[f - 1]
        decided = self.decisions.at(f)
        selected, originals, staff_ids, id_state = self._numbers(f)
        counts = defaultdict(int)
        for d, m in decided.values():
            if d == "masa":
                counts[m] += 1
        tables = self._tables(f, now, counts)
        panes, boxes, present = self._boxes(f, now, decided, selected, originals, staff_ids, id_state)
        self.table_rows += [(f, t["id"], t["activity"], t["prob"]) for t in tables if t["activity"]]
        people = self._people(now, decided, present)
        grid = compose_panes(panes)
        self.video.write(f, grid)
        ok, jpeg = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        occupied = sum(t["full"] for t in tables)
        waiting = sum(p["state"] == "kuyruk" for p in people)
        state = {"clip": self.clip.get("id"), "seq": self.clip["seq"], "frame": f, "t": round(now, 2),
                 "duration": round(self.duration, 2), "processed": self.run.processed, "total": len(self.times),
                 "boxes": boxes, "tables": tables, "people": people, "alerts": list(self.alerts),
                 "present": len(present), "unique": len(self.seen_ids),
                 "seated": sum(d == "masa" for d, _ in (decided.get(g, ("diger", None)) for g in present)),
                 "queue": waiting, "occupied": occupied,
                 "series": [round(now, 1), occupied, len(self.seen_ids), waiting]}
        old = f - self.run.window - 10
        self.decisions.frames.pop(old, None)
        self.log.entries.pop(old, None)
        self.run.emitted = f
        self.run.timing["emit"] += time.perf_counter() - t0
        return now, jpeg.tobytes() if ok else None, state

    def _numbers(self, f):
        """Kutuların ekrandaki numaraları; originals: elle düzeltilen kutularda takibin kendi numarası."""
        view = self.link.view
        with self.link.lock:
            staff_ids = view.staff
            id_state = self.run.processed, view.rounds, view.frame
            selected, originals = {}, {}
            for c, entries in self.log.entries[f].items():
                for local, raw, _, i in entries:
                    g, source = view.lookup(i, c, local, raw)
                    view.mark(i, g)
                    selected[i] = g, source
                    if source == "corrected" and self.link.direct:
                        originals[i] = view.original(i)
        return selected, originals, staff_ids, id_state

    def _tables(self, f, now, counts):
        tables = []
        for table in self.all_tables:
            if counts[table]:
                self.table_last[table] = now
            full = table in self.table_last and now - self.table_last[table] < config.TABLE_EMPTY_SEC
            before = self.table_full.get(table)
            if before is not None and before != full:
                self.alert_id += 1
                self.alerts.append({"id": self.alert_id, "t": round(now, 1), "table": table,
                                    "kind": "full" if full else "empty"})
            self.table_full[table] = full
            if full and not before:
                self.table_since[table] = now
            label = self.decisions.table_label(table, f) if counts[table] else None
            tables.append({"id": table, "full": full, "count": counts[table],
                           "since": round(self.table_since[table], 1) if full else None,
                           "activity": label[0] if label else None, "prob": label[1] if label else None})
        return tables

    def _boxes(self, f, now, decided, selected, originals, staff_ids, id_state):
        present, boxes = set(), []
        panes = self.log.panes.pop(f)
        for ci, c in enumerate(self.cams):
            w, h = self.sizes[c]
            for local, raw, box, i in self.log.entries[f].get(c, []):
                g, source = selected[i]
                self.id_writer.writerow((f, now, c, local, raw, g, source, g in staff_ids, *id_state,
                                         originals.get(i, g)))
                if source == "hidden" or not g:
                    continue
                self.shown.append((i, g))
                self.shown_staff[g][g in staff_ids] += 1
                d, m = decided.get(g, ("diger", None))
                boxes.append([ci, int(g), round(1e4 * box[0] / w), round(1e4 * box[1] / h), round(1e4 * box[2] / w),
                              round(1e4 * box[3] / h), STAFF_KIND if g in staff_ids else KINDS.get(d, 0), m or 0])
                if g not in staff_ids:
                    present.add(g)
        return panes, boxes, present

    def _people(self, now, decided, present):
        for g in present:
            d, m = decided.get(g, ("diger", None))
            p = self.person.get(g)
            if p is None or p[0] != d or p[1] != m:
                self.person[g] = [d, m, now, now]
            else:
                p[3] = now
        for g in list(self.person):
            if now - self.person[g][3] > PERSON_MEMORY_SEC:
                del self.person[g]
        self.seen_ids |= present
        return sorted(({"id": g, "state": d, "table": m, "since": round(s, 1), "elapsed": round(now - s, 1)}
                       for g, (d, m, s, last) in self.person.items() if d in ("masa", "kuyruk")),
                      key=lambda p: (p["state"] != "kuyruk", -p["elapsed"]))
