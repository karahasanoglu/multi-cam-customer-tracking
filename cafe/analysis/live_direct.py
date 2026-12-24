"""Kare kare kimlik: takip (core/multicam/live_tracker.py) ayrı süreçte çalışır, numaraları DirectView tutar."""
import json
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

from threadpoolctl import threadpool_limits

from cafe import config
from cafe.core.multicam import staff, tracklet_ids
from cafe.core.multicam.camera_model import load_sequence_rig
from cafe.core.multicam.live_tracker import LivePeople, load_models
from cafe.core.process import full_speed
from cafe.core.video import source_times

FIXES = Path(__file__).parent / "duzeltmeler.json"


STAFF_MIN_ROWS = 25   # numaranın personel sayılması için en az bu kadar kutu
STAFF_SHARE = .5      # ve kutularının en az bu payı personel izinde
STAFF_VIEWS, STAFF_VIEW_ROWS = 3, 10   # bu kadar kamerada (her birinde en az bu kadar kutu) görülen, kayda uymayan müşteridir
STAFF_WAIT = 100
STAFF_SURE = 8        # bu kadar bakışta kayda uyup çoğunluğu sağlamış numara oturum sonuna kadar personel kalır
STAFF_EVERY = 5       # kayıtlı personel görünüşüne bu kadar karede bir bakılır


def load_fixes(seq):
    """Kesitin elle yazılmış numara düzeltmeleri (duzeltmeler.json): {"eski", "yeni"} ve isteğe bağlı "kamera", "kare":
    [ilk, son]."""
    return json.loads(FIXES.read_text(encoding="utf-8")).get(seq, []) if FIXES.is_file() else []


class StaffLooks:
    """Mekânın kayıtlı personeline (cafe/core/multicam/staff.py) görünüşü uyan numaralar."""

    def __init__(self, registry):
        self.registry = registry
        self.sums = defaultdict(lambda: [0, 0.])
        self.hits, self.looks = Counter(), Counter()
        self.sure = set()
        self.waiting = {}

    def see(self, frame, obs, clean):
        if self.registry["people"]:
            at = {(int(o[1]), int(o[2])): i for i, o in enumerate(obs)}
            self.waiting[frame] = [(at[key], key[0], items[-1][1]) for key, items in clean.items() if key in at]

    def number(self, frame, numbers, alias):
        """Karenin numaraları belli oldu. Dönüş: o ana kadarki personel numaraları."""
        def resolve(g):
            while g in alias:
                g = alias[g]
            return g

        if not self.registry["people"]:
            return set()
        for i, cam, look in self.waiting.pop(frame, ()):
            slot = self.sums[numbers[i], cam]
            slot[0] += 1
            slot[1] = slot[1] + staff._unit(look)
        if frame % STAFF_EVERY == 0:
            total = defaultdict(lambda: defaultdict(lambda: [0, 0.]))
            for (g, cam), (n, s) in self.sums.items():
                slot = total[resolve(g)][cam]
                slot[0] += n
                slot[1] = slot[1] + s
            protos = {g: {c: (staff._unit(s), n) for c, (n, s) in total[g].items() if n >= staff.MIN_CLEAN}
                      for g in {resolve(g) for g in numbers} if g in total}
            protos = {g: v for g, v in protos.items() if v}
            self.looks.update(protos.keys())
            self.hits.update(staff.detect(protos, self.registry).keys())
        looks, hits = Counter(), Counter()
        for g, n in self.looks.items():
            looks[resolve(g)] += n
            hits[resolve(g)] += self.hits[g]
        found = {int(g) for g, n in looks.items() if 2 * hits[g] > n}
        self.sure |= {g for g in found if hits[g] >= STAFF_SURE}
        return found | {int(resolve(g)) for g in self.sure}


def worker(inq, outq, seq, cams, sizes, overrides):
    """Ayrı süreç."""
    full_speed()
    try:
        _work(inq, outq, seq, cams, sizes)
    except Exception:  # noqa: BLE001
        outq.put(("error", traceback.format_exc()))


def _work(inq, outq, seq, cams, sizes):
    rig = load_sequence_rig(config.seq_config(seq, "cameras"), config.seq_config(seq, "tables"), seq, cams, sizes)
    evidence = tracklet_ids.Evidence(cams, rig.projections, sizes, lens=rig.lens)
    tracker = LivePeople(cams, evidence.P, load_models(staff.venue_of(seq)))
    times = source_times(seq)
    looks, known = StaffLooks(staff.load_registry(staff.venue_of(seq))), set()

    def send(found, secs):
        quick, fixed = ([(f, g.tolist()) for f, g in frames] for frames in found)
        alias = dict(tracker.people.alias)
        nonlocal known
        for f, g in quick:
            known = looks.number(f, g, alias)
        outq.put(("direct", quick, fixed, alias, sorted(known), secs))

    with threadpool_limits(1):
        while True:
            msg = inq.get()
            if msg[0] == "stop":
                return
            if msg[0] == "f":
                _, idx, groups, waiting, _ = msg
                t0 = time.perf_counter()
                evidence.add(idx, groups, waiting)
                obs, kpts, emb = evidence._obs, evidence._kpts, evidence._emb
                rows = evidence.rows[-1] if evidence.rows else ()
                looks.see(idx, obs, evidence.clean)
                evidence._obs, evidence._kpts, evidence._emb, evidence.rows = [], [], [], []
                for table in (evidence.frames, evidence.clean, evidence.drift):
                    table.clear()
                found = tracker.update(idx, times[idx - 1], obs, kpts, emb, rows)
                send(found, time.perf_counter() - t0)
            elif msg[0] == "end":
                send(tracker.flush(), 0.)


class DirectView:
    """Kayıt sırasına göre ekrandaki numara."""

    def __init__(self, registered=False, fixes=()):
        """registered: mekânın personel kaydı var mı; fixes: load_fixes."""
        self.fixes = fixes
        self.targets = {r["yeni"] for r in fixes}
        self.at = []
        self.registered, self.views, self.matched = registered, Counter(), set()
        self.numbers, self.alias = [], {}
        self.frames = defaultdict(set)
        self.seen, self.in_staff = Counter(), Counter()
        self.staff = set()
        self.known = set()
        self.rounds, self.frame = 0, 0
        self.fixed = 0

    def resolve(self, g):
        while g in self.alias:
            g = self.alias[g]
        return g

    def update(self, frame, numbers, alias, is_staff, cams=()):
        """frame: numaraları gelen kare (kareler sırayla gelir); is_staff: kutuların yerel izi personel mi; cams:
        kutuların kamerası."""
        self.alias = alias
        self.numbers += numbers
        self.at += [frame] * len(numbers)
        for g, s in zip(numbers, is_staff):
            self.seen[g] += 1
            self.in_staff[g] += bool(s)
        seen, staff = Counter(), Counter()
        for g, n in self.seen.items():
            seen[self.resolve(g)] += n
            staff[self.resolve(g)] += self.in_staff[g]
        self.staff = {g for g, n in seen.items() if n >= STAFF_MIN_ROWS and staff[g] >= STAFF_SHARE * n}
        self.views.update(zip(numbers, cams))
        for g in {self.resolve(g) for g in numbers}:
            if len(self.frames[g]) < STAFF_WAIT:
                self.frames[g].add(frame)
        self.matched |= self.known
        if self.registered:
            views = Counter()
            for (g, c), n in self.views.items():
                views[self.resolve(g), c] += n
            wide = Counter(g for (g, _), n in views.items() if n >= STAFF_VIEW_ROWS)
            matched = {self.resolve(g) for g in self.matched}
            self.staff -= {g for g in self.staff if g not in matched and (wide[g] >= STAFF_VIEWS or len(self.frames[g]) < STAFF_WAIT)}
        self.staff |= {self.resolve(g) for g in self.known}
        self.rounds += 1
        self.frame = frame

    def fix(self, frame, start, numbers):
        """Karenin kesin numaraları; start: karenin ilk kaydının sırası."""
        self.numbers[start:start + len(numbers)] = numbers
        self.fixed = frame

    def __call__(self, i, cam, local, raw):
        return self.lookup(i, cam, local, raw)[0]

    def lookup(self, i, cam, local, raw):
        if i < len(self.numbers):
            if not self.numbers[i]:
                return 0, "hidden"
            for r in self.fixes:
                first, last = r.get("kare", (0, float("inf")))
                if self.numbers[i] == r["eski"] and r.get("kamera", cam) == cam and first <= self.at[i] <= last:
                    return r["yeni"], "corrected"
            if self.numbers[i] in self.targets:
                return self.numbers[i], "direct"
            return self.resolve(self.numbers[i]), "direct"
        return 0, "pending"

    def original(self, i):
        """Takibin verdiği, elle düzeltilmemiş numara."""
        return self.resolve(self.numbers[i]) if i < len(self.numbers) else 0

    def mark(self, i, d):
        """Gösterilen kare kesinleşmiştir; tutulacak bir şey yok."""
