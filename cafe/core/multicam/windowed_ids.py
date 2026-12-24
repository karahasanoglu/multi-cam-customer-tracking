"""Canlı işlemede pencereli kimlik düzeltmesi."""
import queue
import time
from collections import Counter, defaultdict

import numpy as np

from cafe import config
from cafe.core.multicam import tracklet_ids
from cafe.core.multicam.camera_model import load_sequence_rig
from cafe.core.multicam.resolve import resolve_ids
from cafe.core.tracking import zones
from cafe.core.video import source_times

WINDOW_SEC = 90      # kimlik turunun baktığı geçmiş
TURN_SEC = 10        # turlar arası (işlenen kare zamanında); yayın gecikmesine (live.LAG_SEC) eşit
RAW_MIN_ROWS = 25    # çevrimiçi kimliğin numaraya bağlanması için turda en az bu kadar kayıt
RAW_MIN_SHARE = .8   # ve kayıtlarının en az bu oranı aynı numarada


def _prune(evidence, start):
    """Kanıttan start karesinden önceki her şeyi atar (pencere)."""
    for name in ("frames", "clean", "drift"):
        table = getattr(evidence, name)
        for key in list(table):
            items = table[key]
            kept = [x for x in items if (x if name == "frames" else x[0]) >= start]
            if kept:
                table[key] = kept
            else:
                del table[key]
    rows = evidence.all_rows()
    evidence.rows = [rows[rows[:, 0] >= start]] if len(rows) else []
    obs, kpts, emb = evidence.observations()
    keep = obs[:, 0] >= start if len(obs) else np.zeros(0, bool)
    evidence._obs_base = (obs[keep], kpts[keep], emb[keep])
    evidence._obs, evidence._kpts, evidence._emb = [], [], []
    evidence._obs_cache = None


def worker(inq, outq, seq, cams, sizes, overrides):
    """Ayrı süreç."""
    for k, v in overrides.items():
        setattr(tracklet_ids, k, v)
    rig = load_sequence_rig(config.seq_config(seq, "cameras"), config.seq_config(seq, "tables"), seq, cams, sizes)
    areas = zones.load_sequence(seq, cams, sizes)
    evidence = tracklet_ids.Evidence(cams, rig.projections, sizes, lens=rig.lens)
    model = tracklet_ids.load_model("llr")
    cfg = tracklet_ids.ClusterConfig.from_globals()
    clock = dict(enumerate(source_times(seq), 1))
    window, turn = round(WINDOW_SEC * config.FPS), round(TURN_SEC * config.FPS)
    records, offset = [], 0
    relabels, cuts = [], []
    last = done = 0
    outq.put(("ready",))
    while True:
        try:
            msg = inq.get_nowait() if last - done >= turn else inq.get(timeout=.5)
        except queue.Empty:
            msg = None
        if msg is not None:
            if msg[0] == "stop":
                return
            if msg[0] == "f":
                _, idx, groups, waiting, recs = msg
                evidence.add(idx, groups, waiting)
                records.extend(recs)
                last = idx
            elif msg[0] == "m":
                _, relabels, cuts = msg
            continue
        if last - done >= turn and records:
            t0 = time.perf_counter()
            start = last - window + 1
            drop = 0
            while drop < len(records) and records[drop][0] < start:
                drop += 1
            if drop:
                records, offset = records[drop:], offset + drop
            _prune(evidence, start)
            ids, staff_ids = resolve_ids(records, evidence, [], relabels, [c for c in cuts if c >= start], clock,
                                              seq, areas, model, cfg, {}, log=lambda *a: None)
            outq.put(("ids", offset, len(records), last, np.asarray(ids, np.int32),
                      sorted(int(g) for g in staff_ids), time.perf_counter() - t0))
            done = last


class IdView:
    """Kimlik turlarının sonucundan ekrandaki kararlı numaralar. view(satır, kamera, yerel, çevrimiçi kimlik)."""

    def __init__(self):
        self.offset = 0
        self.disp = np.zeros(0, np.int32)
        self.shown = {}
        self.track = {}
        self.raw = {}
        self.extra = {}
        self.staff = set()
        self.next = 1
        self.rounds, self.frame = 0, 0

    def _before(self, i):
        """Kaydın bu turdan önceki numarası: ekranda gösterilen, yoksa önceki turdaki."""
        d = self.shown.get(i)
        if d is None and self.offset <= i < self.offset + len(self.disp):
            d = int(self.disp[i - self.offset])
        return d or 0

    def update(self, offset, keys, raws, ids, staff, frame):
        """offset: turun ilk kaydının sırası; keys: turdaki kayıtların (kamera, yerel) listesi; raws: çevrimiçi
        kimlikleri; ids: turun kimlikleri (0: kimliksiz)."""
        ids = ids.tolist()
        overlap = Counter((k, self._before(offset + j)) for j, k in enumerate(ids))
        mapping, used = {}, set()
        for (k, d), _ in sorted(overlap.items(), key=lambda kv: -kv[1]):
            if k and d and k not in mapping and d not in used:
                mapping[k] = d
                used.add(d)
        for k in sorted(set(ids) - {0} - set(mapping)):
            mapping[k] = self.next
            self.next += 1
        disp = np.array([mapping.get(k, 0) for k in ids], np.int32)
        track = {key: d for key, d in zip(keys, disp.tolist()) if d}
        votes = defaultdict(Counter)
        for r, d in zip(raws, disp.tolist()):
            if r and d:
                votes[r][d] += 1
        raw = {}
        for r, cnt in votes.items():
            d, k = cnt.most_common(1)[0]
            total = sum(cnt.values())
            if total >= RAW_MIN_ROWS and k >= RAW_MIN_SHARE * total:
                raw[r] = d
        self.offset, self.disp, self.track, self.raw = offset, disp, track, raw
        self.staff = {mapping[g] for g in staff if g in mapping}
        self.shown = {i: d for i, d in self.shown.items() if i >= offset}
        self.rounds += 1
        self.frame = frame

    def __call__(self, i, cam, local, raw):
        return self.lookup(i, cam, local, raw)[0]

    def lookup(self, i, cam, local, raw):
        """Return the display ID and the branch that supplied it."""
        j = i - self.offset
        if 0 <= j < len(self.disp) and self.disp[j]:
            return int(self.disp[j]), "corrected"
        d = self.track.get((cam, local))
        if d:
            return d, "local_fallback"
        d = self.raw.get(raw)
        if d:
            return d, "raw_fallback"
        if not raw:
            return 0, "unassigned"
        d = self.extra.get(raw)
        if d is None:
            d = self.extra[raw] = self.next
            self.next += 1
        return d, "provisional"

    def mark(self, i, d):
        """Kayıt ekranda d numarasıyla gösterildi (sonraki turlar bu numarayı korur)."""
        if d:
            self.shown[i] = d
