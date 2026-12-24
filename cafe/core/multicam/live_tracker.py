"""Canlı kimlik takibi (deneysel): kare kare çalışır; numarayı anında verir, yayın gecikmesi içinde kesinleştirir."""

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment

from cafe import config
from cafe.core.multicam.tracklet_ids import ObsCol, RowCol

MODEL_DIR = config.MODELS / "live_tracker"
WARM = 15            # açılışta birlikte çözülen kare
WARM_PASSES = 3      # açılış karelerinin ileri geri geçiş sayısı
HOLD = 40            # yeni numaranın ekrana çıkması için ısrar etmesi gereken görünür kare
LOOK = 50
DELAY_STICK, DELAY_LINK, DELAY_CONTRA = 20., .5, .3   # gösterilen numaranın, 3B uyumun ve uyumsuzluğun ağırlığı
MERGE_ODDS, MERGE_TIMES, MERGE_EVERY = 2., 2, 5       # öğrenilmiş birleştirme: log-oran, üst üste onay, kaç karede bir
GHOST_AGREE, GHOST_CLEAR, GHOST_BOXES = 3, 3, 26
REPAIR_OVERLAP = .4   # iki kutu bu kadar örtüştüyse numaraları o anda karışmış olabilir (küçük kutuya oran)
LEAP = 1.6           # m; numara, öbür numara doğduğunda bir anda bundan uzağa geçtiyse iki ayrı kişi olabilir
LEAP_LOOK = .6       # oradaki kişi eski sahibine bundan az benziyorsa birleştirilmez
LEAP_WAIT = 50       # kare; henüz net görülmediyse karar en çok bu kadar bekletilir
LEAP_GAP = 15        # kare; eski numara doğumdan en çok bu kadar önce görülmüş olmalı
TAKE_FRAMES, TAKE_AGE = 12, 60
TAKE_VIEWS, TAKE_LOOK = 2, .5       # en az bu kadar kamerada; yer sıçraması varsa görünüş en az bu kadar benzemeli
CHECK_EVERY, CHECK_WINDOW = 10, 150   # kamera denetimi (_check_cameras): kaç karede bir, son kaç kareye bakarak
CHECK_LOOK, CHECK_PLACE, CHECK_NO_PLACE, CHECK_ZERO = 18.85, 5.94, 2.66, 11.28   # görünüş ve yerden "aynı kişi" log-oranı
CHECK_MIN = 15       # iz en az bu kadar karede görülmeli
CHECK_LONE, CHECK_OPEN, CHECK_SWAP, CHECK_AGAIN = 1., 4.5, 6., 1.2
CLEAR_LOOK, CLEAR_OWN, CLEAR_GAP = .8, .65, .2   # açık görünen kutu başka numaraya bu kadar benziyor, kendisininkine benzemiyor
CLEAR_SEEN, CLEAR_HIDDEN = .4, .3    # açık görünen ve kapalı kutunun ortalama görünürlüğü
CHECK_KEEP = 300     # kare; bu denetimin kararını 3B kanıt bu süre boyunca geri çeviremez
STUCK_LIKE, STUCK_SELF, STUCK_VIEWS, STUCK_TIMES = .75, .55, 3, 3   # tek kamerada başkasına takılı kalan eski numara
GONE = 10
TABLE_WINDOW, TABLE_FRAMES, TABLE_BOXES = 40, 30, 12
GHOST_SEEN = .1      # ortalama görünürlüğü bundan az olan kutu hayalet sayılır
TABLE_NOW = 10       # kare; numara bir kamerada bundan uzun süredir yoksa orada eksik sayılır
TABLE_PLACE, TABLE_NEXT = 1., 1.5      # kutu eni cinsinden yer farkı: aynı masada ve komşu masada
SPOT, SPOT_FAR = .42, .6            # iki numara aynı yerde: aradaki uzaklığın medyanı ve %90'ı (m)
SPOT_FRAMES, SPOT_WINDOW = 40, 200  # en az bu kadar karede ve son bu kadar kare içinde
REPAIR_BACK = 60      # kare; karışma en çok bu kadar geride aranır
MAX_TRACKS = 150     # kamera başına tutulan iz; dolunca en eski görülenler unutulur
MAX_PEOPLE = 100     # tutulan kişi; dolunca en eski görülen unutulur
CAMERA_NEW = -3.0

P = dict(app_gain=20., app_zero=.76, app_max=4., cross_gain=15., cross_zero=.58, cross_max=2.5, occluded=.12,
         agree=(3.8, 3.4, 2.0), disagree=(-1.5, -1.4, -.5), pair_cap=6., pos_feet=.45, pos_single=.8, pos_grow=.8,
         project=2., project_width=.35, same_track=6., overlap=6., overlap_gap=5, lost_sec=3., lost_penalty=2.,
         memory=.1, sweeps=3, new_clean=-5., new_hidden=-14., new_track=-3., learned=2., gallery=8, gallery_min=3,
         merge=7., merge_decay=.93, merge_cos=.80, jump=1., jump_look=.75, jump_frames=15, together_max=3, together_frames=300,
         exchange=60., exchange_warm=15., exchange_decay=.98, exchange_cap=25.)

UPPER, TORSO, ALL_KP = list(range(7)), [5, 6, 11, 12], list(range(17))


def load_models(venue=None):
    """(kamera izi modeli, kişi seçici, birleştirme kararı). venue: Cafe mekân harfi; onun modeli yoksa bütün
    mekânlarla eğitilen."""
    name = venue if venue and (MODEL_DIR / f"camera_{venue}.joblib").is_file() else "all"
    return tuple(joblib.load(MODEL_DIR / f"{kind}_{name}.joblib") for kind in ("camera", "person", "merge"))


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def _ioa(a, b):
    """Kesişim / küçük kutunun alanı."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return 0. if w <= 0 or h <= 0 else w * h / (min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-9)


def _overlaps(a, b):
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    i = np.maximum(w, 0) * np.maximum(h, 0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (area_a[:, None] + area_b[None] - i + 1e-6), i / (np.minimum(area_a[:, None], area_b[None]) + 1e-6)


def _margin(m, axis):
    """Değerin aynı satır / sütundaki en iyi rakibine farkı."""
    z = np.where(np.isnan(m), -3., m)
    if z.shape[axis] < 2:
        return np.full(m.shape, np.nan)
    r = np.sort(z, axis)
    first, second = np.take(r, [-1], axis), np.take(r, [-2], axis)
    return z - np.where(z >= first, second, first)


def _log_odds(model, x, eps):
    p = np.clip(model.predict_proba(x)[:, 1], eps, 1 - eps)
    return np.log(p / (1 - p))


class CameraTracker:
    """Tek kameranın izleri."""
    FIELDS = ("kp", "slow", "box", "slow_box", "gallery", "gallery_n", "emb", "frame", "length", "vis", "iou", "ids")

    def __init__(self, model, dim):
        self.model, self.n, self.next = model, 0, 1
        m = MAX_TRACKS + 60
        self.kp, self.slow = np.zeros((m, 17, 3)), np.zeros((m, 17, 3))
        self.box, self.slow_box = np.zeros((m, 4)), np.zeros((m, 4))
        self.gallery, self.emb = np.zeros((m, dim)), np.zeros((m, dim))
        self.gallery_n, self.frame, self.length = np.zeros(m), np.zeros(m), np.zeros(m)
        self.vis, self.iou, self.ids = np.zeros(m), np.zeros(m), np.zeros(m, int)

    def _forget(self):
        keep = np.sort(np.argsort(-self.frame[:self.n], kind="stable")[:MAX_TRACKS * 3 // 4])
        for name in self.FIELDS:
            v = getattr(self, name)
            v[:len(keep)] = v[keep]
            v[len(keep):] = 0
        self.n = len(keep)

    def _update(self, t, f, box, kp, emb, vis, iou):
        new, ok = self.length[t] == 0, kp[:, 2] > .3
        if new:
            self.kp[t] = self.slow[t] = kp
            self.box[t] = self.slow_box[t] = box
            self.emb[t] = emb
        else:
            fresh = ok | (f - self.frame[t] > 10)
            self.kp[t][fresh] = kp[fresh]
            self.kp[t][~fresh, 2] *= .8
            a = np.where(self.slow[t][:, 2] > .3, .08, 1.)
            self.slow[t][ok] = (self.slow[t] * (1 - a[:, None]) + kp * a[:, None])[ok]
            self.box[t] = box
            self.slow_box[t] = self.slow_box[t] * .92 + box * .08
            self.emb[t] = self.emb[t] * .7 + .3 * emb
        if new or (vis > .6 and iou < .4):
            w = 1 / min(self.gallery_n[t] + 1, 40)
            self.gallery[t] = self.gallery[t] * (1 - w) + emb * w
            self.gallery_n[t] += 1
        self.frame[t], self.vis[t], self.iou[t] = f, vis, iou
        self.length[t] += 1

    def features(self, f, box, kp, emb, vis, iou):
        """iz x kutu x özellik (sıra eğitimdekiyle aynı olmalı)."""
        n, one = self.n, np.ones((self.n, len(box)))
        size = np.sqrt(np.maximum((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]), 400))[None]

        def distance(k, idx):
            a, b = k[:n, None][:, :, idx], kp[None][:, :, idx]
            m = (a[..., 2] > .3) & (b[..., 2] > .3)
            d = np.linalg.norm(a[..., :2] - b[..., :2], axis=-1) / size[..., None]
            c = m.sum(-1)
            return np.where(c > 0, (np.minimum(d, 3) * m).sum(-1) / np.maximum(c, 1), np.nan), c

        def unit(z):
            return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
        upper, upper_n = distance(self.kp, UPPER)
        torso, _ = distance(self.kp, TORSO)
        body, body_n = distance(self.kp, ALL_KP)
        slow_upper, _ = distance(self.slow, UPPER)
        slow_torso, _ = distance(self.slow, TORSO)
        over, inside = _overlaps(self.box[:n], box)
        slow_over, _ = _overlaps(self.slow_box[:n], box)
        look, recent = unit(self.gallery[:n]) @ emb.T, unit(self.emb[:n]) @ emb.T
        height = np.log(((box[:, 3] - box[:, 1])[None] + 1) / ((self.box[:n, 3] - self.box[:n, 1])[:, None] + 1))
        x = [upper, upper_n * one, torso, body, body_n * one, slow_upper, slow_torso, over, inside, slow_over, look,
             np.minimum(self.gallery_n[:n], 50)[:, None] * one, recent,
             np.minimum(f - self.frame[:n], 300)[:, None] * one, np.minimum(self.length[:n], 200)[:, None] * one,
             self.vis[:n, None] * one, self.iou[:n, None] * one, vis[None] * one, iou[None] * one, height]
        for m in (-body, over, look, -slow_upper):
            x += [_margin(m, 0), _margin(m, 1)]
        return np.stack(x, -1).astype(np.float32)

    def update(self, f, box, kp, emb, vis, iou):
        """Kutuların iz numaraları."""
        if self.n > MAX_TRACKS:
            self._forget()
        k, chosen = len(box), np.full(len(box), -1)
        if self.n:
            x = self.features(f, box, kp, emb, vis, iou)
            score = _log_odds(self.model, x.reshape(-1, x.shape[-1]), 1e-5).reshape(x.shape[:2]).T
            score = score + (f - self.frame[:self.n] <= 1)[None]
            r, c = linear_sum_assignment(-np.concatenate([score, np.full((k, k), CAMERA_NEW)], 1))
            chosen[r] = np.where(c < self.n, c, -1)
        for j in range(k):
            if chosen[j] < 0:
                chosen[j] = self.n
                self.ids[self.n] = self.next
                self.n += 1
                self.next += 1
            self._update(chosen[j], f, box[j], kp[j], emb[j], vis[j], iou[j])
        return self.ids[chosen].copy()


class _Profile:
    """Seçicinin bir kişi hakkında bildikleri."""
    __slots__ = ("gallery", "box", "pos", "placed", "last")

    def __init__(self):
        self.gallery, self.box, self.pos, self.placed, self.last = {}, {}, None, -999, -999


class Chooser:
    """Kutu - kişi çiftinin özellikleri ve onların belleği."""
    SIZE = 26

    def __init__(self, projections):
        self.projections, self.people, self.track, self.history = projections, {}, {}, {}

    def features(self, f, i, o, emb, agree, contra, now, cands):
        """i: kutu; now: bu karede yerleşmiş kişi -> {kamera: kutu}; cands: aday kişiler."""
        q = o[i]
        c, local, b = int(q[ObsCol.CAM]), int(q[ObsCol.LOCAL]), q[3:7]
        proj, hist, seen = self.projections[c], self.history.get((c, local), {}), self.track.get((c, local))
        total = sum(hist.values())
        x = np.full((len(cands), self.SIZE), np.nan)
        cx, width = (b[0] + b[2]) / 2, max(b[2] - b[0], 20)
        for z, g in zip(x, cands):
            p = self.people[g]
            if c in p.gallery:
                v, n = p.gallery[c]
                z[0], z[1] = emb[i] @ v / np.linalg.norm(v), min(n, 50)
            others = [emb[i] @ v / np.linalg.norm(v) for e, (v, _) in p.gallery.items() if e != c]
            if others:
                z[2], z[3] = max(others), np.mean(others)
            z[4], z[5] = q[ObsCol.VIS], q[ObsCol.IOU]
            if c in p.box:
                last, frame = p.box[c]
                z[6], z[7], z[8] = _iou(b, last), _ioa(b, last), min(f - frame, 300)
                z[9] = np.log((b[3] - b[1]) / max(last[3] - last[1], 1))
                z[10], z[11] = (cx - (last[0] + last[2]) / 2) / width, (b[3] - last[3]) / width
            if p.pos is not None:
                h = proj @ np.array([p.pos[0], p.pos[1], 1., 1.])
                z[12] = np.clip((h[0] / h[2] - cx) / width, -9, 9) if h[2] > 0 else 9
                z[13] = min(f - p.placed, 300)
                if np.isfinite(q[ObsCol.FX]):
                    z[14] = min(np.hypot(*(q[11:13] - p.pos)), 9)
                z[15] = q[ObsCol.FEET]
            placed = [j for e, j in now.get(g, {}).items() if e != c]
            z[16], z[17], z[18] = sum(agree[i, j] for j in placed), sum(contra[i, j] for j in placed), len(placed)
            z[19], z[20] = hist.get(g, 0) / total if total else np.nan, min(total, 200)
            z[21], z[22] = (float(seen[0] == g), min(f - seen[1], 300)) if seen else (np.nan, np.nan)
            z[23] = min(f - p.last, 300)
        if len(cands) > 1:
            for col, v in ((24, np.where(np.isnan(x[:, 0]), .5, x[:, 0])), (25, x[:, 16] - x[:, 17])):
                r = np.sort(v)
                x[:, col] = v - np.where(v == r[-1], r[-2], r[-1])
        return x

    def update(self, f, o, emb, labels, good, xy, ia, ib):
        places = {}
        for a, b, z in zip(ia[good], ib[good], xy[good]):
            if labels[a] == labels[b]:
                places.setdefault(int(labels[a]), []).append(z)
        for i, g in enumerate(labels):
            g, c, local = int(g), int(o[i, ObsCol.CAM]), int(o[i, ObsCol.LOCAL])
            p = self.people.setdefault(g, _Profile())
            if o[i, ObsCol.VIS] > .5 and o[i, ObsCol.IOU] < .3 and not o[i, ObsCol.QUEUE]:
                v = p.gallery.get(c)
                if v is None:
                    p.gallery[c] = [emb[i].astype(float).copy(), 1]
                else:
                    v[1] += 1
                    a = max(1 / v[1], .03)
                    v[0] = v[0] * (1 - a) + emb[i] * a
            p.box[c], p.last, self.track[c, local] = (o[i, 3:7], f), f, (g, f)
            h = self.history.setdefault((c, local), {})
            for k in h:
                h[k] *= .98
            h[g] = h.get(g, 0) + 1
            if g not in places and p.placed < f - 10 and np.isfinite(o[i, ObsCol.FX]) and o[i, ObsCol.VIS] > .3:
                p.pos = np.array(o[i, 11:13])
        for g, z in places.items():
            p, z = self.people[g], np.median(z, 0)
            p.pos = z if p.pos is None or p.placed < f - 10 else p.pos * .4 + z * .6
            p.placed = f

    def merge(self, keep, drop):
        a, b = self.people.get(keep), self.people.pop(drop, None)
        if b is not None:
            if a is None:
                self.people[keep] = b
            else:
                for c, v in b.gallery.items():
                    if c in a.gallery:
                        u = a.gallery[c]
                        n = u[1] + v[1]
                        u[0], u[1] = (u[0] * u[1] + v[0] * v[1]) / n, n
                    else:
                        a.gallery[c] = v
                for c, v in b.box.items():
                    if c not in a.box or a.box[c][1] < v[1]:
                        a.box[c] = v
                if b.last > a.last and b.pos is not None:
                    a.pos, a.placed = b.pos, b.placed
                a.last = max(a.last, b.last)
        for k, v in self.track.items():
            if v[0] == drop:
                self.track[k] = (keep, v[1])
        for h in self.history.values():
            if drop in h:
                h[keep] = h.get(keep, 0) + h.pop(drop)

    def exchange(self, x, y, c):
        """x ve y'nin c kamerasındaki görüntüsü yer değiştirir."""
        if x not in self.people or y not in self.people:
            return
        for name in ("gallery", "box"):
            _swap(getattr(self.people[x], name), getattr(self.people[y], name), c)
        other = {x: y, y: x}
        for k, v in self.track.items():
            if k[0] == c and v[0] in other:
                self.track[k] = (other[v[0]], v[1])
        for k, h in self.history.items():
            if k[0] == c:
                a, b = h.pop(x, None), h.pop(y, None)
                if b is not None:
                    h[x] = b
                if a is not None:
                    h[y] = a


def _swap(a, b, key):
    u, v = a.pop(key, None), b.pop(key, None)
    if v is not None:
        a[key] = v
    if u is not None:
        b[key] = u


class Ledger:
    """Numara çiftlerinin görüldükleri andan beri biriken kanıtı; öğrenilmiş karar "ikisi aynı kişi" diyorsa numaralar
    birleşir."""
    SIZE = MAX_PEOPLE + 60
    AGREE, CONTRA, TOGETHER = 0, 1, 2

    def __init__(self, cams, dim):
        n, c = self.SIZE, len(cams)
        self.cams, self.slot, self.free = list(cams), {}, list(range(n))
        self.pair = np.zeros((6, n, n))
        self.look, self.looks = np.zeros((n, c, dim)), np.zeros((n, c))
        self.count, self.first, self.last = np.zeros(n), np.zeros(n), np.zeros(n)
        self.box, self.box_frame = np.zeros((n, c, 4)), np.full((n, c), -1e6)
        self.handover = np.full((n, n), np.nan)

    def _slot(self, g, f):
        if g not in self.slot:
            if not self.free:
                self.free.append(self.slot.pop(min(self.slot, key=lambda q: self.last[self.slot[q]])))
            i = self.slot[g] = self.free.pop(0)
            self.pair[:, i] = self.pair[:, :, i] = 0
            self.look[i] = self.looks[i] = self.count[i] = 0
            self.first[i], self.box_frame[i] = f, -1e6
            self.handover[i] = self.handover[:, i] = np.nan
        return self.slot[g]

    def join(self, keep, drop):
        if keep not in self.slot or drop not in self.slot:
            return
        a, b = self.slot[keep], self.slot.pop(drop)
        self.pair[:, a] += self.pair[:, b]
        self.pair[:, :, a] += self.pair[:, :, b]
        self.pair[:, a, a] = 0
        for v in (self.look, self.looks, self.count):
            v[a] += v[b]
        self.first[a], self.last[a] = min(self.first[a], self.first[b]), max(self.last[a], self.last[b])
        m = self.box_frame[b] > self.box_frame[a]
        self.box[a][m], self.box_frame[a][m] = self.box[b][m], self.box_frame[b][m]
        self.free.append(b)

    def add(self, f, o, emb, numbers, ia, ib, result, weight, clean):
        k = np.array([self._slot(int(g), f) for g in numbers])
        c = np.array([self.cams.index(int(x)) for x in o[:, ObsCol.CAM]])
        self.pair[3:] *= .98
        for value, kind in ((1, self.AGREE), (-1, self.CONTRA)):
            m = result == value
            for z in (kind, kind + 3):
                np.add.at(self.pair[z], (k[ia[m]], k[ib[m]]), weight[m] + .05)
                np.add.at(self.pair[z], (k[ib[m]], k[ia[m]]), weight[m] + .05)
        i, j = np.nonzero((c[:, None] == c[None]) & (k[:, None] != k[None]))
        v = np.where(clean[i] & clean[j], 1., .3)
        for z in (self.TOGETHER, self.TOGETHER + 3):
            np.add.at(self.pair[z], (k[i], k[j]), v)
        used = np.array(list(self.slot.values()))
        for i, a in enumerate(k):
            gap = f - self.box_frame[used, c[i]]
            for b in used[(gap > 0) & (gap <= 50) & (self.box_frame[used, c[i]] > self.box_frame[a, c[i]])]:
                v = np.nanmax([self.handover[a, b], _iou(o[i, 3:7], self.box[b, c[i]])])
                self.handover[a, b] = self.handover[b, a] = v
        for i, a in enumerate(k):
            self.count[a] += 1
            self.last[a] = self.box_frame[a, c[i]] = f
            self.box[a, c[i]] = o[i, 3:7]
            if clean[i]:
                self.look[a, c[i]] += emb[i]
                self.looks[a, c[i]] += 1

    def features(self, f, numbers):
        """Karede görülen numaraların bütün numaralarla çiftleri (özellik sırası eğitimdekiyle aynı olmalı)."""
        g = np.array(sorted(self.slot))
        k = np.array([self.slot[x] for x in g])
        old = np.flatnonzero(self.count[k] >= 5)
        now = np.flatnonzero(np.isin(g, numbers) & (self.count[k] >= 5))
        unit = self.look[k] / (np.linalg.norm(self.look[k], axis=2, keepdims=True) + 1e-9)
        known, whole = self.looks[k] >= 3, self.look[k].sum(1)
        whole = whole / (np.linalg.norm(whole, axis=1, keepdims=True) + 1e-9)
        x, pairs = [], []
        for i in now:
            for j in old:
                if j == i or (g[j] > g[i] and j in now):
                    continue
                a, b = k[i], k[j]
                p = self.pair[:, a, b]
                if p[0] + p[3] <= 0 and p[2] > 20:
                    continue
                m = known[i] & known[j]
                same, w = (unit[i] * unit[j]).sum(1)[m], np.minimum(self.looks[a], self.looks[b])[m]
                cross = unit[i][known[i]] @ unit[j][known[j]].T
                lo, hi = (a, b) if self.count[a] < self.count[b] else (b, a)
                x.append([p[0], p[1], p[0] / (p[0] + p[1]) if p[0] + p[1] > 0 else np.nan, p[2], p[3], p[4],
                          p[3] / (p[3] + p[4]) if p[3] + p[4] > .01 else np.nan, p[5],
                          (same * w).sum() / w.sum() if len(same) else np.nan, same.min() if len(same) else np.nan,
                          len(same), w.max() if len(same) else 0, cross.mean() if cross.size else np.nan,
                          whole[i] @ whole[j], self.count[lo], self.count[hi], f - self.last[b],
                          f - self.first[lo], f - self.first[hi], self.handover[a, b], p[2] / self.count[lo]])
                pairs.append((int(g[i]), int(g[j])))
        return np.array(x, np.float32).reshape(-1, 21), pairs


class _Person:
    __slots__ = ("id", "pos", "spread", "t", "views", "gallery", "cross", "n", "born", "placed",
                 "path", "looks")

    def __init__(self, number, t):
        self.id, self.pos, self.spread, self.t, self.views, self.gallery = number, None, 1., t, {}, {}
        self.cross, self.n, self.born, self.placed = None, 0, t, -99
        self.path = []
        self.looks = []


class People:
    """Bütün kameraların kutularını kalıcı kişilere atar."""

    def __init__(self, cams, projections, model, judge=None):
        self.cams, self.projections, self.model, self.judge = list(cams), projections, model, judge
        self.met = {}
        self.held = {}
        self.seats = []
        self.near = {}
        self.nobody = {}
        self.missing = {}
        self.confirmed = {}
        self.doubts, self.redraw = {}, []
        self.clarity = {}
        self.looks_of, self.places = {}, []
        self.past, self.stuck = {}, {}
        self.votes, self.fixed, self.retired, self.apart = {}, {}, [], set()
        self.traded = []
        self.ledger, self.approved = None, {}
        self.chooser = Chooser(projections)
        self.people, self.next, self.f, self.warming = {}, 1, 0, False
        self.alias = {}
        self.memory = {}
        self.last = {}
        self.seen = {}
        self.shown = {}
        self.close = {}
        self.together = {}
        size = MAX_PEOPLE + 60
        self.views = np.zeros((size, len(self.cams), size, len(self.cams)))
        self.slot = {}

    def _appearance(self, emb, cam, quality, people):
        out = np.zeros((len(emb), len(people)))
        for j, x in enumerate(people):
            for c in self.cams:
                k = np.flatnonzero(cam == c)
                if not len(k):
                    continue
                g = x.gallery.get(c)
                if g is not None and len(g) >= P["gallery_min"]:
                    v = np.sort(emb[k] @ np.stack(g).T, 1)[:, -3:].mean(1)
                    out[k, j] = np.clip(P["app_gain"] * (v - P["app_zero"]), -P["app_max"], P["app_max"])
                elif x.cross is not None:
                    out[k, j] = np.clip(P["cross_gain"] * (emb[k] @ x.cross - P["cross_zero"]), -P["cross_max"],
                                        P["cross_max"])
        return out * quality[:, None]

    def _position(self, o, cam, box, people, age):
        n = len(o)
        out, known = np.zeros((n, len(people))), np.isfinite(o[:, ObsCol.FX])
        sigma = np.where(o[:, ObsCol.FEET] > 0, P["pos_feet"], P["pos_single"])
        for j, x in enumerate(people):
            if x.pos is not None:
                d2 = ((o[:, 11:13] - x.pos) ** 2).sum(1) / (sigma ** 2 + (x.spread + P["pos_grow"] * age[j]) ** 2)
                out[known, j] = np.clip(1 - d2[known] / 2, -4, 1)
        out *= np.clip(o[:, ObsCol.VIS], .3, 1)[:, None]
        cx, width = (box[:, 0] + box[:, 2]) / 2, np.maximum(box[:, 2] - box[:, 0], 20)
        for j, x in enumerate(people):
            if x.pos is None or self.f - x.placed > 10:
                continue
            for c in self.cams:
                k = np.flatnonzero(cam == c)
                if not len(k):
                    continue
                h = self.projections[c] @ np.array([x.pos[0], x.pos[1], 1., 1.])
                if h[2] <= 0:
                    out[k, j] -= 3
                    continue
                du = (h[0] / h[2] - cx[k]) / width[k]
                out[k, j] += P["project"] * np.clip(1.5 - (du / P["project_width"]) ** 2 / 2, -4, 1.5)
        return out

    def _continuity(self, cams, tracks, boxes, people, age):
        out = np.zeros((len(boxes), len(people)))
        for j, x in enumerate(people):
            for i, c in enumerate(cams):
                view = x.views.get(c)
                if view is None:
                    continue
                gap = self.f - view[2]
                if view[0] == tracks[i]:
                    out[i, j] += P["same_track"] * .97 ** (gap - 1)
                if gap <= P["overlap_gap"]:
                    out[i, j] += P["overlap"] * (max(_iou(boxes[i], view[1]), 0) - .3) * .8 ** (gap - 1)
        return out - np.where(age > P["lost_sec"], P["lost_penalty"], 0)[None]

    def _choose(self, o, emb, cams, tracks, people, fresh, agree, contra):
        """Öğrenilmiş seçicinin log-oranları."""
        n, st = len(o), self.chooser
        now, held = {}, {}
        for i in range(n):
            g = st.track.get((cams[i], tracks[i]))
            if not fresh[i] and g and g[0] in self.people:
                now.setdefault(g[0], {})[cams[i]] = i
                held[cams[i], g[0]] = i
        out, xs, where = np.full((n, len(people)), -9.), [], []
        for i in range(n):
            cand = [j for j, x in enumerate(people) if x.id in st.people and held.get((cams[i], x.id), i) == i]
            if not cand:
                continue
            placed = now if fresh[i] else {h: {e: z for e, z in v.items() if z != i} for h, v in now.items()}
            xs.append(st.features(self.f, i, o, emb, agree, contra, placed, [people[j].id for j in cand]))
            where += [(i, j) for j in cand]
        if xs:
            w = np.array(where)
            out[w[:, 0], w[:, 1]] = _log_odds(self.model, np.concatenate(xs), 1e-4)
        return out

    def update(self, t, o, emb, ia, ib, result, weight, xy):
        """o: OBS_COLS satırları (LOCAL: kamera izi); ia, ib: çift kanıtının kutu sıraları."""
        self.f += 1
        n = len(o)
        if not n:
            return np.zeros(0, int)
        if len(self.people) > MAX_PEOPLE:
            self._forget()
        cams, tracks = o[:, ObsCol.CAM].astype(int).tolist(), o[:, ObsCol.LOCAL].astype(int).tolist()
        cam, boxes, vis, iou = np.array(cams), o[:, 3:7].tolist(), o[:, ObsCol.VIS], o[:, ObsCol.IOU]
        clean = (vis > .6) & (iou < .3) & (o[:, ObsCol.CUT] == 0)
        quality = np.minimum(np.where(clean, 1., np.clip((vis - .3) / .5, 0, 1) * np.clip((.8 - iou) / .6, 0, 1) * .7
                                      + P["occluded"]), 1)
        good, bad = result == 1, result == -1
        agree, contra, pairs = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
        if len(ia):
            w = weight + .1
            agree[ia[good], ib[good]] = agree[ib[good], ia[good]] = w[good]
            contra[ia[bad], ib[bad]] = contra[ib[bad], ia[bad]] = w[bad]
            level = np.where(weight > .6, 0, np.where(weight > .2, 1, 2))
            index = np.array([self.cams.index(c) for c in cams])
            many = np.stack([(agree > 0)[:, cam == c].sum(1) for c in self.cams], 1)
            k = np.maximum(np.maximum(many[ia, index[ib]], many[ib, index[ia]]), 1)
            v = np.where(good, np.array(P["agree"])[level] / k, np.where(bad, np.array(P["disagree"])[level], 0.))
            pairs[ia, ib] = pairs[ib, ia] = v
        people = list(self.people.values())
        chosen = np.full(n, -1)
        if people:
            m, ids = len(people), [x.id for x in people]
            age = np.array([t - x.t for x in people])
            base = self._appearance(emb, cam, quality, people) + self._position(o, cam, np.asarray(boxes), people, age)
            steady = self._continuity(cams, tracks, boxes, people, age)
            memory, has = np.zeros((n, m)), np.zeros(n, bool)
            for i in range(n):
                a = self.memory.get((cams[i], tracks[i]))
                if a is not None and self.f - a[1] <= 10:
                    before = self.last.get((cams[i], tracks[i]))
                    jump = _iou(boxes[i], before[0]) < .05 or (clean[i] and before[1] is not None
                                                               and emb[i] @ before[1] < .55)
                    if not jump:
                        memory[i], has[i] = [a[0].get(g, 0.) for g in ids], True
            fresh = np.array([self.seen.get((c, k), -9) < self.f - 1 for c, k in zip(cams, tracks)])
            learned = self._choose(o, emb, cams, tracks, people, fresh, agree, contra)
            new = np.where(fresh, P["learned"] * P["new_track"],
                           P["new_clean"] * quality + P["new_hidden"] * (1 - quality))
            support = np.zeros((n, m))
            for it in range(P["sweeps"] + 1):
                seen_now = base + np.clip(support, -P["pair_cap"], P["pair_cap"])
                smooth = np.where(has[:, None], P["memory"] * seen_now + (1 - P["memory"]) * memory, seen_now)
                score = np.where(fresh[:, None], P["learned"] * learned, smooth + steady + learned)
                before = chosen.copy()
                for c in self.cams:
                    k = np.flatnonzero(cam == c)
                    if len(k):
                        cost = np.concatenate([score[k], np.repeat(new[k][:, None], len(k), 1)], 1)
                        r, j = linear_sum_assignment(-cost)
                        chosen[k[r]] = np.where(j < m, j, -1)
                if it and (before == chosen).all():
                    break
                z, placed = np.zeros((n, m)), chosen >= 0
                z[np.flatnonzero(placed), chosen[placed]] = 1
                support = pairs @ z
            for i in range(n):
                self.memory[cams[i], tracks[i]] = (dict(zip(ids, smooth[i])), self.f)
        who = [people[j] if j >= 0 else None for j in chosen]
        self._births(t, cam, vis, who, pairs)
        self._meet(o, cam, who)
        self._exchange(cam, who, pairs)
        if not self.warming:
            self._note(o, emb, cams, tracks, ia, ib, good, xy)
            at = {}
            for x, key in zip(who, zip(cams, tracks)):
                at.setdefault(x.id, []).append(key)
            for g, found in at.items():
                if len(found) == 1 and not self.people[g].gallery and self.clarity.get(found[0], 1.) < CLEAR_HIDDEN:
                    self.nobody[g, found[0][0]] = self.f
            if self.f % CHECK_EVERY == 0:
                self.nobody = {k: f for k, f in self.nobody.items() if f > self.f - LOOK}
                self._check_cameras(cam, who, list(zip(cams, tracks)))
            self._keep_looks(o, emb, cams, who)
            if self.f % 5 == 0:
                self._free_stuck(cam, cams, who, boxes)
                self._wrong_table(cam, who)
        groups = {}
        for i, x in enumerate(who):
            groups.setdefault(x.id, []).append(i)
        self._remember(t, o, emb, cams, tracks, boxes, clean, who, groups, ia, ib, good, xy)
        out = np.array([x.id for x in who])
        for g in self.shown:
            self.shown[g] *= .95
        for g, v in zip(out.tolist(), vis):
            self.shown[g] = self.shown.get(g, 0) + (1. if v >= .3 else .2)
        self._merge(t, cams, tracks, emb, pairs, groups, out)
        if self.judge is not None and not self.warming:
            self._merge_learned(o, emb, out, ia, ib, result, weight, clean)
        self.chooser.update(self.f, o, emb, out, good, xy, ia, ib)
        if not self.warming:
            self._retire(out)
            self._keep_number(cams, tracks, out)
            self._same_spot(cam, out, tracks)
            self._same_table(o, cam, out, tracks)
        for key, g in zip(zip(cams, tracks), out.tolist()):
            self.held.setdefault(key, []).append((self.f, g))
            del self.held[key][:-80]
        return out

    def _keep_number(self, cams, tracks, out):
        """Bir kişinin izleri birkaç kare içinde bütün kameralarda aynı yeni numaraya geçtiyse kişi değişmemiştir: iki
        numara birleşir ve eskisi kalır."""
        live, moved = set(out.tolist()), {}
        for key, g in zip(zip(cams, tracks), out.tolist()):
            old = next((h for f, h in self.held.get(key, ()) if self.f - f <= TAKE_FRAMES), g)
            while old in self.alias:
                old = self.alias[old]
            if old != g and old in self.people and old not in live:
                moved.setdefault(old, []).append(g)
        for old, new in moved.items():
            g = new[0]
            if len(new) < TAKE_VIEWS or len(set(new)) > 1 or g not in self.people:
                continue
            x, y = self.people[old], self.people[g]
            if x.n < TAKE_AGE or y.n >= x.n:
                continue
            together = self.together.get(tuple(sorted((old, g))), ())
            if sum(self.f - f < P["together_frames"] for f in together) >= P["together_max"]:
                continue
            alike = self._alike(x, y)
            if (alike is not None and alike < .6) or self._replaced(x, y, cams, tracks, out):
                continue
            self.shown[old] = max(self.shown.get(old, 0), self.shown.get(g, 0) + 1)
            self._join(old, g, out)

    def _replaced(self, old, new, cams, tracks, out):
        """Yeni numara doğarken eski numara başka yere sıçramış ve bu, ayrılanın yerine gelen başka biri olabilir mi."""
        distance, alike = self._leap(old, new)
        if distance is None or distance <= LEAP:
            return False
        if alike is None or alike < TAKE_LOOK:
            return True
        if alike >= LEAP_LOOK:
            return False
        born = new.path[0][0]
        before = [[g for f, g in self.held.get((cams[i], tracks[i]), ()) if f < born]
                  for i in np.flatnonzero(out == new.id)]
        before = [h for h in before if h]
        return not before or any(2 * sum(g == old.id for g in h) <= len(h) for h in before)

    def _same_spot(self, cam, out, tracks):
        """Uzun süre aynı yerde duran ve hiçbir kamerada birlikte görünmeyen iki numara aynı kişidir: aynı sandalyede
        iki kişi oturamaz. 3B kanıtın bir kamerada yanıldığı yerler içindir."""
        numbers = sorted(set(out.tolist()))
        views = {g: set(cam[out == g].tolist()) for g in numbers}
        for i, a in enumerate(numbers):
            for b in numbers[i + 1:]:
                if a not in self.people or b not in self.people:
                    continue
                if views[a] & views[b]:
                    self.near.pop((a, b), None)
                    continue
                x, y = self.people[a], self.people[b]
                if x.pos is None or y.pos is None:
                    continue
                seen = self.near.setdefault((a, b), [])
                seen.append((self.f, float(np.hypot(*(x.pos - y.pos)))))
                del seen[:-150]
                if self.f % 10 or len(seen) < SPOT_FRAMES or seen[-SPOT_FRAMES][0] < self.f - SPOT_WINDOW:
                    continue
                far = [d for f, d in seen if f >= self.f - SPOT_WINDOW]
                if np.median(far) < SPOT and np.percentile(far, 90) < SPOT_FAR:
                    del self.near[a, b]
                    alike = self._alike(x, y)
                    single = b if len(views[b]) == 1 else a if len(views[a]) == 1 else None
                    if alike is not None and alike < TAKE_LOOK and single:
                        self._lend(a if single == b else b, single, min(views[single]), cam, out, tracks)
                    else:
                        self._join(a, b, out)
        if self.f % 100 == 0:
            self.near = {k: v for k, v in self.near.items() if v[-1][0] > self.f - SPOT_WINDOW}

    def _tables(self, live):
        """Son karelerden: numara -> kameralar, (numara, kamera) -> oturduğu masa, (numara, kamera) -> [(orta x, en)]."""
        seen, where, views, table = {}, {}, {}, {}
        for frame in self.seats:
            for c, g, t, x, w in frame:
                while g in self.alias:
                    g = self.alias[g]
                seen.setdefault((g, c), []).append(t)
                where.setdefault((g, c), []).append((x, w))
        for (g, c), ts in seen.items():
            if g in live and g in self.people:
                views.setdefault(g, set()).add(c)
                top = max(set(ts), key=ts.count)
                if len(ts) >= TABLE_BOXES and top >= 0 and ts.count(top) >= .7 * len(ts):
                    table[g, c] = top
        return views, table, where

    def _wrong_table(self, cam, who):
        """Bir numara bu kamerada başka masada, öteki kameraların en az ikisinde kendi masasındaysa ve bu masanın öteki
        kameralardaki bir oturanı burada yoksa (ya da onun masasındaysa) ikisinin bu kameradaki görüntüsü yer
        değiştirir."""
        if len(self.seats) < TABLE_FRAMES:
            return
        views, table, where = self._tables({x.id for x in who})
        for c in self.cams:
            home = {}
            for g in views:
                at = [table[g, e] for e in views[g] if e != c and (g, e) in table]
                if len(at) >= 2 and len(set(at)) == 1:
                    home[g] = at[0]
            for x, t in home.items():
                now = table.get((x, c), t)
                if now == t:
                    continue
                own = self._seat_gap(self.people[x], c, where[x, c])
                fits = [(self._seat_gap(self.people[y], c, where[x, c]), y) for y, ty in home.items()
                        if y != x and ty == now and (c not in views[y] or table.get((y, c)) == t)]
                fits = sorted(f for f in fits if f[0] is not None)
                if own is None or not fits or fits[0][0] > TABLE_PLACE or fits[0][0] >= own:
                    continue
                y, i, before = fits[0][1], self.cams.index(c), len(self.traded)
                k = np.array([self._slot(g.id) for g in who])
                self._trade(self.people[x], self.people[y], i, cam, who, k, checked=True)
                del self.traded[before:]
                self.traded.append((x, y, c, LOOK))
                self.fixed[i, x] = self.fixed[i, y] = self.f + CHECK_KEEP
                self.seats = [[(e, {x: y, y: x}.get(g, g) if e == c else g, *rest) for e, g, *rest in frame]
                              for frame in self.seats]
                return

    def _same_table(self, o, cam, out, tracks):
        """Aynı masadakiler her kamerada aynı kişilerdir."""
        self.seats.append([(int(c), int(g), int(t), (a + b) / 2, max(b - a, 20.)) for c, g, t, a, b in
                           zip(cam, out, o[:, ObsCol.TABLE], o[:, ObsCol.X1], o[:, ObsCol.X2])])
        del self.seats[:-TABLE_WINDOW]
        if self.f % 5 or len(self.seats) < TABLE_FRAMES:
            return
        views, table, where = self._tables(set(out.tolist()))
        found = []
        for c in self.cams:
            here = [g for g in views if (g, c) in table]
            away = {}
            for g in views:
                at = {table[g, e] for e in views[g] if (g, e) in table}
                if c not in views[g] and len(at) == 1:
                    away[g] = at.pop()
            for b in here:
                for a, t in away.items():
                    if a == b or views[a] & views[b] or tuple(sorted((a, b))) in self.apart:
                        continue
                    same = t == table[b, c]
                    if any(table.get((b, e), t) != t for e in views[b]) and same:
                        continue
                    x, y = self.people[a], self.people[b]
                    if not same:
                        alike = self._alike(x, y)
                        if min(x.n, y.n) < TABLE_WINDOW or (alike is not None and alike < TAKE_LOOK):
                            continue
                    off = self._seat_gap(x, c, where[b, c])
                    if off is not None and off <= (TABLE_PLACE if same else TABLE_NEXT / 3):
                        found.append((off + (not same), a, b))
            now = {g for frame in self.seats[-TABLE_NOW:] for e, g, *_ in frame if e == c}
            ghost = {}
            for i, g in enumerate(out.tolist()):
                if cam[i] != c:
                    ghost[g] = max(ghost.get(g, 0.), self.clarity.get((int(cam[i]), tracks[i]), 1.))
            for b in here:
                if b not in now or self.people[b].gallery or ghost.get(b, 0.) > GHOST_SEEN:
                    continue
                for a in views:
                    x, at = self.people[a], {table[a, e] for e in views[a] if (a, e) in table}
                    if a == b or a in now or not x.gallery or x.n < 2 * self.people[b].n or at != {table[b, c]}:
                        continue
                    off = self._seat_gap(x, c, where[b, c])
                    if off is not None and off <= TABLE_PLACE and views[a] & views[b]:
                        self._lend(a, b, c, cam, out, tracks)
                        return
        used = set()
        for _, a, b in sorted(found):
            if not {a, b} & used:
                used |= {a, b}
                self.near.pop((min(a, b), max(a, b)), None)
                self._join(a, b, out)

    def _lend(self, a, b, c, cam, out, tracks):
        """b başka birinin numarası ve c kamerasında a'nın kutusuna kaymış: yalnız bu kutu a'ya geçer, b'nin
        görünüşleri kalır."""
        for i in np.flatnonzero((out == b) & (cam == c)):
            out[i] = a
            scores = self.memory.get((c, tracks[i]), ({},))[0]
            scores[a], scores[b] = scores.get(b, 0.), scores.get(a, 0.)
        x, y = self.people[a], self.people[b]
        if c in y.views:
            x.views[c] = y.views.pop(c)
        self.traded.append((a, b, c, LOOK if not y.gallery else 0))
        self.fixed[self.cams.index(c), a] = self.f + CHECK_KEEP
        self.seats = [[(e, a if e == c and g == b else g, *rest) for e, g, *rest in f] for f in self.seats]

    def _seat_gap(self, x, c, places):
        """Kişinin yerinin c kamerasındaki izdüşümü ile oradaki kutunun yatay farkı (kutu eni cinsinden)."""
        if x.pos is None:
            return None
        h = self.projections[c] @ np.array([*x.pos, 1., 1.])
        if h[2] <= 0:
            return None
        return float(np.median([abs(h[0] / h[2] - m) / w for m, w in places]))

    def _births(self, t, cam, vis, who, pairs):
        """Yeni kişiler; 3B'de uyuşan kutular tek kişi olarak başlar."""
        n = len(who)
        for i in np.argsort(-vis):
            if who[i] is not None:
                continue
            best = None
            for x in {id(y): y for y in who if y is not None and y.born == t and y.n == 0}.values():
                members = [a for a in range(n) if who[a] is x]
                if any(cam[a] == cam[i] for a in members):
                    continue
                v = pairs[i, members].sum()
                if v > 1.5 and (best is None or v > best[0]):
                    best = v, x
            if best:
                who[i] = best[1]
            else:
                who[i] = self.people[self.next] = _Person(self.next, t)
                self.next += 1

    def _remember(self, t, o, emb, cams, tracks, boxes, clean, who, groups, ia, ib, good, xy):
        places, vis = {}, o[:, ObsCol.VIS]
        for a, b, g, z in zip(ia, ib, good, xy):
            if g and who[a] is who[b]:
                places.setdefault(who[a].id, []).append(z)
        for g, members in groups.items():
            x, z = self.people[g], None
            if g in places:
                z, spread, a = np.median(places[g], 0), .2, .6
                x.placed = self.f
            else:
                known = [i for i in members if np.isfinite(o[i, ObsCol.FX]) and vis[i] > .3]
                if known:
                    i = max(known, key=lambda i: (o[i, ObsCol.FEET], vis[i]))
                    z, spread, a = o[i, 11:13], .4 if o[i, ObsCol.FEET] else .7, .3
            if z is not None:
                x.pos = np.array(z) if x.pos is None else x.pos + a * (z - x.pos)
                x.spread = spread
            for i in members:
                x.views[cams[i]] = (tracks[i], boxes[i], self.f)
                if clean[i] and not o[i, ObsCol.QUEUE]:
                    self._learn_look(x, cams[i], emb[i])
            x.t = t
            x.n += 1
            if x.pos is not None:
                x.path = x.path[-150:] + [(self.f, x.pos.copy())]
            if self.f % 10 == 0:
                x.looks = x.looks[-11:] + [(self.f, {c: list(v) for c, v in x.gallery.items()})]
        for i, key in enumerate(zip(cams, tracks)):
            before = self.last.get(key)
            self.last[key] = (boxes[i], emb[i] if clean[i] else before[1] if before else None)
            self.seen[key] = self.f

    def _learn_look(self, x, c, e):
        g = x.gallery.setdefault(c, [])
        best = max((float(e @ v) for v in g), default=1.)
        if len(g) >= P["gallery_min"] and best <= .65:
            return
        if len(g) < P["gallery"]:
            if len(g) < P["gallery_min"] or best < .95:
                g.append(e)
        elif self.f % 5 == 0:
            j = int(np.argmax([e @ v for v in g]))
            v = .8 * g[j] + .2 * e
            g[j] = v / np.linalg.norm(v)
        x.cross = e.copy() if x.cross is None else x.cross * .95 + .05 * e
        x.cross /= np.linalg.norm(x.cross)

    def _slot(self, g):
        if g not in self.slot:
            k = min(set(range(len(self.views))) - set(self.slot.values()))
            self.slot[g] = k
            self.views[k] = 0
            self.views[:, :, k] = 0
        return self.slot[g]

    def _meet(self, o, cam, who):
        """Aynı kamerada üst üste binen kişileri not eder: numaralar en çok bu anlarda karışır."""
        self.traded = []
        if self.warming:
            return
        for c in np.unique(cam):
            k = np.flatnonzero(cam == c)
            for i, a in enumerate(k):
                for b in k[i + 1:]:
                    v = _ioa(o[a, 3:7], o[b, 3:7])
                    if v > REPAIR_OVERLAP:
                        seen = self.met.setdefault((int(c), *sorted((who[a].id, who[b].id))), [])
                        seen.append((self.f, v))
                        del seen[:-REPAIR_BACK]
        if self.f % 100 == 0:
            self.met = {key: v for key, v in self.met.items() if self.f - v[-1][0] <= REPAIR_BACK}

    def _exchange(self, cam, who, pairs):
        """Biriken 3B kanıt bir kameradaki görüntünün başka kişiye ait olduğunu açıkça gösteriyorsa iki kişinin o
        kameradaki görüntüleri yer değiştirir."""
        u, index = self.views, np.array([self.cams.index(c) for c in cam])
        k = np.array([self._slot(x.id) for x in who])
        limit = P["exchange_warm"] if self.warming else P["exchange"]
        u *= P["exchange_decay"]
        i, j = np.nonzero(pairs)
        u[k[i], index[i], k[j], index[j]] += np.clip(pairs[i, j], -1.5, 2.5)
        np.clip(u, -P["exchange_cap"], P["exchange_cap"], out=u)
        for _ in range(3):
            ks = np.unique(k)
            total = u[ks][:, :, ks].sum(3)
            own = np.stack([total[a, :, a] for a in range(len(ks))])
            gain = total + total.transpose(2, 1, 0) - own[:, :, None] - own.T[None]
            present = np.zeros((len(ks), len(self.cams)), bool)
            present[np.searchsorted(ks, k), index] = True
            gain[~present] = -1e9
            for a in range(len(ks)):
                gain[a, :, a] = -1e9
            gain[total < limit / 4] = -1e9
            a, c, b = np.unravel_index(gain.argmax(), gain.shape)
            number = {v: g for g, v in self.slot.items()}
            if gain[a, c, b] >= limit:
                self._trade(self.people[number[ks[a]]], self.people[number[ks[b]]], c, cam, who, k)
                continue
            return

    def _trade(self, x, y, c, cam, who, k, checked=False):
        """x ve y'nin c sıralı kameradaki görüntüleri yer değiştirir."""
        u, cc = self.views, self.cams[c]
        if not checked and any(self.fixed.get((c, g.id), 0) > self.f for g in (x, y)):
            for g in (x, y):
                k = self._slot(g.id)
                u[k, c] = 0
                u[:, :, k, c] = 0
            return
        met = [v for v in self.met.get((cc, *sorted((x.id, y.id))), ()) if self.f - v[0] <= REPAIR_BACK]
        if met and not self.warming:
            self.traded.append((x.id, y.id, cc, self.f - max(met, key=lambda v: v[1])[0]))
        _swap(x.views, y.views, cc)
        _swap(x.gallery, y.gallery, cc)
        self.chooser.exchange(x.id, y.id, cc)
        for key, (scores, _) in self.memory.items():
            if key[0] == cc:
                scores[x.id], scores[y.id] = scores.get(y.id, 0.), scores.get(x.id, 0.)
        kx, ky = self._slot(x.id), self._slot(y.id)
        r = u[kx, c].copy()
        u[kx, c] = u[ky, c]
        u[ky, c] = r
        r = u[:, :, kx, c].copy()
        u[:, :, kx, c] = u[:, :, ky, c]
        u[:, :, ky, c] = r
        for i in range(len(who)):
            if cam[i] == cc and (who[i] is x or who[i] is y):
                who[i] = y if who[i] is x else x
                k[i] = self._slot(who[i].id)

    def _note(self, o, emb, cams, tracks, ia, ib, good, xy):
        """Denetimin kullanacağı son görünüşler ve üçgenlenen yerler."""
        keys = list(zip(cams, tracks))
        for i, key in enumerate(keys):
            self.clarity[key] = .9 * self.clarity.get(key, o[i, ObsCol.VIS]) + .1 * o[i, ObsCol.VIS]
            if o[i, ObsCol.VIS] > .05 and o[i, ObsCol.IOU] < .6:
                seen = self.looks_of.setdefault(key, [])
                seen.append((self.f, emb[i], (o[i, 3] + o[i, 5]) / 2, max(o[i, 5] - o[i, 3], 20.)))
                del seen[:-CHECK_WINDOW]
        self.places.append((self.f, [(keys[a], keys[b], z) for a, b, z in zip(ia[good], ib[good], xy[good])]))
        del self.places[:-CHECK_WINDOW]
        if self.f % 100 == 0:
            self.looks_of = {k: v for k, v in self.looks_of.items() if v[-1][0] > self.f - CHECK_WINDOW}
            self.fixed = {k: f for k, f in self.fixed.items() if f > self.f}
            self.clarity = {k: v for k, v in self.clarity.items() if k in self.looks_of or k in keys}

    def _check_cameras(self, cam, who, keys):
        """Her kameradaki numaralar topluca denetlenir."""
        tracks = {}
        for key, x in zip(keys, who):
            tracks.setdefault(x.id, {})[key[0]] = key
        owner = {key: g for g, v in tracks.items() for key in v.values()}
        look, place = {}, {}
        for g, v in tracks.items():
            for c, key in v.items():
                seen = [e for f, e, *_ in self.looks_of.get(key, ()) if f > self.f - CHECK_WINDOW]
                if len(seen) >= 8:
                    m = np.mean(seen, 0)
                    look[g, c] = m / (np.linalg.norm(m) + 1e-9)
        for f, found in self.places:
            for a, b, z in found:
                if a in owner and owner[a] == owner.get(b):
                    place.setdefault(owner[a], {}).setdefault(f, []).append((a[0], b[0], z))
        lone = {g for g in tracks if len(tracks[g]) == 1 or sum(map(len, place.get(g, {}).values())) < 8}
        doubts = {}
        for c in self.cams:
            for x, y in self._clear_mistakes(c, tracks, look):
                key = tracks[x][c], x, y
                doubts[key] = self.doubts.get(key, 0) + 1
                if doubts[key] >= 3:
                    self.confirmed[key] = self.f
        for (key, x, y), f in list(self.confirmed.items()):
            c = key[0]
            if owner.get(key) not in (x, y) or f <= self.f - CHECK_WINDOW or y not in self.people or (
                    owner[key] == x and y in tracks and c in tracks[y] and self.clarity.get(tracks[y][c], 1.) >= CLEAR_HIDDEN):
                del self.confirmed[key, x, y]
                self.missing.pop(key, None)
                continue
            nobody = [g for (g, e), f in self.nobody.items() if e == c and f > self.f - LOOK and g not in (x, y)
                      and g in self.people and not self.people[g].gallery]
            missing = [g for g in tracks if c not in tracks[g] and g not in (x, y) and self.people[g].gallery]
            if len(missing) == 1:
                self.missing[key] = missing[0]
            self.redraw.append((key, x, y, nobody, self.missing.get(key)))
        self.doubts = doubts
        votes = {}
        for c in self.cams:
            for chain, to, gain in self._reassign(c, tracks, look, place, lone):
                closed = to[chain[-1]] == chain[0]
                single = not closed and chain[0] in lone
                known = closed and all(self.fixed.get((self.cams.index(c), g), 0) > self.f for g in chain)
                if gain < (CHECK_AGAIN if known else CHECK_LONE if single else CHECK_SWAP if closed else CHECK_OPEN):
                    continue
                key = c, tuple(tracks[g][c] for g in chain), tuple(to[g] for g in chain)
                votes[key] = self.votes.get(key, 0) + 1
                if votes[key] >= (2 if single else 3):
                    self._shift(c, chain, to, closed, tracks, cam, who)
                    self.votes = {}
                    return
        self.votes = votes

    def _clear_mistakes(self, c, tracks, look):
        """c kamerasında açık görünen ama kendi numarasına değil, burada kapalı bir kutuya yapışmış başka numaraya
        benzeyenler: [(numara, doğrusu)] (B_s01: sırada mavi tişörtlü adam 3 yerine 2 olmuştu)."""
        found = []
        for x, v in tracks.items():
            if c not in v or (x, c) not in look or self.clarity.get(v[c], 0.) < CLEAR_SEEN:
                continue
            like = {}
            for y in tracks:
                others = [look[y, e] @ look[x, c] for e in self.cams if e != c and (y, e) in look]
                if others:
                    like[y] = float(np.mean(others))
            if x not in like or like[x] > CLEAR_OWN:
                continue
            y = max(like, key=like.get)
            rest = max((s for g, s in like.items() if g != y), default=0.)
            free = c in tracks[y] and self.clarity.get(tracks[y][c], 1.) < CLEAR_HIDDEN
            if like[y] >= CLEAR_LOOK and like[y] - rest >= CLEAR_GAP / 2 and like[y] - like[x] >= CLEAR_GAP and free:
                found.append((x, y))
        return found

    def _reassign(self, c, tracks, look, place, lone):
        """c kamerasının en iyi toplu ataması, değişen zincirler olarak: [(numaralar, {numara: yeni numara}, kazanç)]."""
        ids = list(tracks)
        mine = [g for g in ids if (g, c) in look and len(self.looks_of[tracks[g][c]]) >= CHECK_MIN]
        if not mine:
            return []
        score = np.full((len(mine), len(ids)), -50.)
        start = self.f - CHECK_WINDOW
        seen = []
        for x in mine:
            v = np.array([(f - start, cx, w) for f, _, cx, w in self.looks_of[tracks[x][c]] if f > start]).reshape(-1, 3)
            seen.append((v[:, 0].astype(int), v[:, 1], v[:, 2]))
        for j, y in enumerate(ids):
            others = [look[y, e] for e in self.cams if e != c and (y, e) in look]
            if (c in tracks[y] and y not in mine) or not others:
                continue
            others = np.array(others)
            at = np.full(CHECK_WINDOW + 1, np.nan)
            for f, found in place.get(y, {}).items():
                z = [z for a, b, z in found if c not in (a, b)]
                if z and f > start:
                    h = self.projections[c] @ np.array([*np.mean(np.sort(z, 0)[[(len(z) - 1) // 2, len(z) // 2]], 0), 1., 1.])
                    at[f - start] = h[0] / h[2] if h[2] > 0 else 1e6
            for i, x in enumerate(mine):
                f, cx, w = seen[i]
                off = np.abs(at[f] - cx) / w
                off = off[~np.isnan(off)]
                score[i, j] = (CHECK_LOOK * float(np.mean(others @ look[x, c])) - CHECK_ZERO
                               - (CHECK_PLACE * min(float(np.median(off)), 1.5) if len(off) >= 8 else CHECK_NO_PLACE))
        now = np.array([ids.index(x) for x in mine])
        for i, x in enumerate(mine):
            if len(tracks[x]) == 1 or score[i, now[i]] <= -50:
                score[i, now[i]] = 0.
            elif x in lone:
                score[i, now[i]] = max(score[i, now[i]], 0.)
        r, j = linear_sum_assignment(-score)
        to = {mine[a]: ids[b] for a, b in zip(r, j) if mine[a] != ids[b]}
        value = {mine[a]: score[a, b] for a, b in zip(r, j)}
        gain = {mine[a]: score[a, b] - score[a, now[a]] for a, b in zip(r, j)}
        came, left, chains = {b: a for a, b in to.items()}, sorted(to), []
        while left:
            chain = [left[0]]
            while to[chain[-1]] in to and to[chain[-1]] != chain[0]:
                chain.append(to[chain[-1]])
            if to[chain[-1]] != chain[0]:
                while chain[0] in came:
                    chain.insert(0, came[chain[0]])
            left = [g for g in left if g not in chain]
            if min(value[g] for g in chain) >= 0:
                chains.append((chain, to, sum(gain[g] for g in chain)))
        return chains

    def _shift(self, c, chain, to, closed, tracks, cam, who):
        """Zincirdeki her numaranın c kamerasındaki görüntüsü `to` numarasına geçer; yayınlanmamış karelere de
        uygulanır."""
        i, first, before = self.cams.index(c), chain[0], len(self.traded)
        k = np.array([self._slot(x.id) for x in who])
        for g in [to[g] for g in (chain[:-1] if closed else chain)]:
            self._trade(self.people[first], self.people[g], i, cam, who, k, checked=True)
        del self.traded[before:]
        for g in chain:
            self.fixed[i, to[g]] = self.f + CHECK_KEEP
            self.traded.append((to[g], g, c, LOOK))
        if not closed and len(tracks[first]) == 1:
            x = self.people[first]
            x.views.pop(c, None)
            x.gallery.pop(c, None)
            if x.gallery or x.views:
                self.apart.add(tuple(sorted((first, to[first]))))
            else:
                self.retired.append((to[first], first))

    def _keep_looks(self, o, emb, cams, who):
        """Her numaranın her kameradaki net görünüşü: bütün geçmişi ve son 15 karesi."""
        for i in np.flatnonzero((o[:, ObsCol.VIS] > .6) & (o[:, ObsCol.IOU] < .4)):
            h = self.past.setdefault((who[i].id, int(cams[i])), [0, 0., []])
            h[0], h[1] = h[0] + 1, h[1] + emb[i]
            h[2].append((self.f, emb[i]))
            del h[2][:-15]
        if self.f % 100 == 0:
            self.past = {k: h for k, h in self.past.items() if k[0] in self.people}

    def _now_like(self, number, seen_in, old):
        """Numaranın şu anki net görünüşünün eski görünüşlere (kamera -> birim vektör) benzerliği; bilinmiyorsa None."""
        found = []
        for c in seen_in:
            recent = [e for f, e in self.past.get((number, c), (0, 0., ()))[2] if f > self.f - 20]
            if len(recent) >= 3:
                m = np.mean(recent, 0)
                m = m / (np.linalg.norm(m) + 1e-9)
                found += [old[c] @ m] if c in old else [u @ m for u in old.values()]
        return float(np.mean(found)) if found else None

    def _free_stuck(self, cam, cams, who, boxes):
        """Eski numara yalnız bir kamerada, eski sahibine benzemeyen birinde kalmış; eski sahibi ise öteki kameralarda
        yeni bir numarayla dolaşıyorsa ikisi numaralarını değiştirir (B_s01: 2 baristada kalmış, kadın 33 olmuştu)."""
        live = {}
        for c, x in zip(cams, who):
            live.setdefault(x.id, set()).add(int(c))
        stuck = {}
        for x, at in live.items():
            if len(at) > 1 or self.people[x].n < TAKE_AGE:
                continue
            old = {}
            for (g, c), (n, total, recent) in self.past.items():
                if g == x and n >= 20 and c not in at:
                    u = total - sum(e for _, e in recent) if n >= 40 else total
                    old[c] = u / (np.linalg.norm(u) + 1e-9)
            own = self._now_like(x, at, old) if old else None
            if not old or (own is not None and own > STUCK_SELF):
                continue
            for y, places in live.items():
                if y == x or len(places) < STUCK_VIEWS or self.people[y].n >= self.people[x].n:
                    continue
                like = self._now_like(y, places, old)
                if like is not None and like >= STUCK_LIKE:
                    stuck[x, y] = self.stuck.get((x, y), 0) + 1
        self.stuck = stuck
        for (x, y), n in stuck.items():
            if n >= STUCK_TIMES:
                k, before = np.array([self._slot(g.id) for g in who]), len(self.traded)
                moved = [int(c) for c in self.cams]
                for c in moved:
                    self._trade(self.people[x], self.people[y], self.cams.index(c), cam, who, k, checked=True)
                    self.fixed[self.cams.index(c), x] = self.f + CHECK_KEEP
                del self.traded[before:]
                self.traded += [(x, y, c, LOOK) for c in moved]
                self._give_back(self.people[y], cam, cams, who, boxes, k)
                self.past = {key: h for key, h in self.past.items() if key[0] != y}
                self.stuck = {}
                return

    def _give_back(self, y, cam, cams, who, boxes, k):
        """Eski numaranın takılı kaldığı kişi şimdi y numarasını taşıyor."""
        live = {g.id: g for g in who}
        for i in [i for i, g in enumerate(who) if g is y]:
            c = int(cams[i])
            here = {g.id for g, e in zip(who, cams) if int(e) == c}
            near = [(_iou(boxes[i], g.views[c][1]), g.id) for g in live.values()
                    if g.id not in here and c in g.views and g.views[c][2] > self.f - CHECK_WINDOW]
            if not near or max(near)[0] < .3:
                continue
            own = live[max(near)[1]]
            count, gone = len(self.traded), self.f - own.views[c][2]
            self._trade(own, y, self.cams.index(c), cam, who, k, checked=True)
            del self.traded[count:]
            self.traded.append((own.id, y.id, c, min(gone - 1, LOOK)))
            self.fixed[self.cams.index(c), own.id] = self.f + CHECK_KEEP

    def _retire(self, out):
        """Yalnız bir kamerada, yanlışlıkla açılmış numara asıl numarayla birleşir."""
        for keep, drop in self.retired:
            if keep in self.people and drop in self.people and not (out == drop).any():
                self.shown[keep] = max(self.shown.get(keep, 0), self.shown.get(drop, 0) + 1)
                self._join(keep, drop, out)
        self.retired = []

    def _merge(self, t, cams, tracks, emb, pairs, groups, out):
        """Aynı kişinin iki numarası: 3B'de sürekli uyuşanlar ve kaybolmuş birine çok benzeyen yeni numaralar."""
        numbers = list(groups)
        for k in self.close:
            self.close[k] *= P["merge_decay"]
        for a, first in enumerate(numbers):
            for second in numbers[a + 1:]:
                key = tuple(sorted((first, second)))
                ma, mb = groups[key[0]], groups[key[1]]
                shared = {cams[i] for i in ma} & {cams[i] for i in mb}
                if shared:
                    self.together[key] = (self.together.get(key, []) + [self.f] * len(shared))[-8:]
                v = pairs[np.ix_(ma, mb)].sum()
                if v or key in self.close:
                    self.close[key] = self.close.get(key, 0) + np.clip(v, -3, 4)
        candidates = [k for k, v in self.close.items() if v > P["merge"]]
        for g in numbers:
            x = self.people.get(g)
            if x is None or not 3 <= x.n <= 150 or x.n % 3:
                continue
            best = sorted(((s, y.id) for y in self.people.values() if y.id < x.id and t - y.t >= .5
                           for s in [self._alike(x, y)] if s is not None), reverse=True)
            if best and best[0][0] > P["merge_cos"] and (len(best) < 2 or best[0][0] - best[1][0] > .05):
                candidates.append((best[0][1], x.id))
        for keep, drop in candidates:
            if keep not in self.people or drop not in self.people:
                continue
            if sum(self.f - f < P["together_frames"] for f in self.together.get((keep, drop), ())) >= P["together_max"]:
                continue
            s = self._alike(self.people[keep], self.people[drop])
            if s is not None and s < .6:
                continue
            if self._jumped(self.people[keep], self.people[drop], emb, cams, groups):
                self._hand_over(keep, drop, cams, tracks, groups, out)
            elif not self._strangers(keep, drop, False):
                self._join(keep, drop, out)

    def _jumped(self, old, new, emb, cams, groups):
        """Eski numara, yeni numara doğduğunda bir anda başka yere geçmiş ve oradaki kişi eski sahibine benzemiyor mu."""
        distance, alike = self._leap(old, new)
        if distance is not None and distance > LEAP and alike is not None and alike < LEAP_LOOK:
            return True
        if P["jump"] is None or not old.looks or new.pos is None:
            return False
        born = self.f - new.n
        before = [(f, z) for f, z in old.path if f < born]
        if not before or born - before[-1][0] > P["jump_frames"] or np.hypot(*(before[-1][1] - new.pos)) <= P["jump"]:
            return False
        looks = old.looks[-3:][0][1]
        s = [float(np.sort(np.stack(looks[cams[i]]) @ emb[i])[-3:].mean())
             for i in groups.get(old.id, []) + groups.get(new.id, []) if len(looks.get(cams[i], ())) >= P["gallery_min"]]
        return bool(s) and float(np.mean(s)) < P["jump_look"]

    @staticmethod
    def _leap(old, new):
        """Yeni numara doğduğunda eski numaranın bir anda kaç metre öteye geçtiği ve yeni numaradaki kişinin, eski
        numaranın doğumdan önceki görünüşüne benzerliği."""
        if not new.path:
            return None, None
        born, place = new.path[0]
        before = [(f, z) for f, z in old.path if f < born]
        if not before or born - before[-1][0] > LEAP_GAP:
            return None, None
        looks = next((v for f, v in reversed(old.looks) if f <= born), {})
        s = [float(np.sort(np.stack(looks[c]) @ e)[-3:].mean()) for c, seen in new.gallery.items()
             if len(looks.get(c, ())) >= P["gallery_min"] for e in seen]
        return float(np.hypot(*(before[-1][1] - place))), float(np.mean(s)) if s else None

    def _strangers(self, first, second, learned):
        """Birleştirme şimdilik yapılmasın mı: biri ayrılırken gelen yeni kişi onun numarasıyla birleşmesin."""
        old, new = self.people[min(first, second)], self.people[max(first, second)]
        distance, alike = self._leap(old, new)
        if distance is None or distance <= LEAP:
            return False
        return new.n < LEAP_WAIT if alike is None else learned and alike < LEAP_LOOK

    def _hand_over(self, old, new, cams, tracks, groups, out):
        """Eski numaranın bu karedeki görüntüleri yeni kişiye geçer; eski kişi son bilinen yerinde ve görünüşünde
        kalır."""
        x, y, st = self.people[old], self.people[new], self.chooser
        for i in groups.get(old, []):
            c, key = cams[i], (cams[i], tracks[i])
            if c not in y.views or y.views[c][2] < self.f:
                y.views[c] = x.views[c]
            x.views.pop(c, None)
            if key in self.memory:
                scores = self.memory[key][0]
                scores[old], scores[new] = scores.get(new, 0.), scores.get(old, 0.)
            if key in st.track:
                st.track[key] = (new, st.track[key][1])
            h = st.history.get(key)
            if h and old in h:
                h[new] = h.get(new, 0) + h.pop(old)
            if old in st.people:
                st.people[old].box.pop(c, None)
            out[i] = new
        x.gallery = {c: list(v) for c, v in x.looks[-3:][0][1].items()}
        before = [z for f, z in x.path if f < self.f - y.n]
        x.pos, x.placed = before[-1].copy(), -99
        if old in st.people:
            st.people[old].pos = before[-1].copy()
        if old in self.slot:
            k = self.slot[old]
            self.views[k] = self.views[:, :, k] = 0
        self.close.pop(tuple(sorted((old, new))), None)

    def _merge_learned(self, o, emb, out, ia, ib, result, weight, clean):
        if self.ledger is None:
            self.ledger = Ledger(self.cams, emb.shape[1])
        self.ledger.add(self.f, o, emb, out, ia, ib, result, weight, clean)
        if self.f % MERGE_EVERY:
            return
        x, pairs = self.ledger.features(self.f, out)
        if not len(x):
            return
        odds, approved = _log_odds(self.judge, x, 1e-5), {}
        for i in np.argsort(-odds):
            if odds[i] < MERGE_ODDS:
                break
            approved[pairs[i]] = self.approved.get(pairs[i], 0) + 1
            if approved[pairs[i]] >= MERGE_TIMES and all(g in self.people for g in pairs[i]) \
                    and (self.warming or not self._strangers(*pairs[i], True)):
                self._join(*sorted(pairs[i]), out)
        self.approved = approved

    def _join(self, first, second, out):
        """İki numarayı birleştirir; daha çok kutuda görünen numara kalır."""
        if tuple(sorted((first, second))) in self.apart:
            return
        keep, drop = (second, first) if self.shown.get(second, 0) > self.shown.get(first, 0) else (first, second)
        a, b = self.people[keep], self.people[drop]
        for c, v in b.views.items():
            if c not in a.views or a.views[c][2] < v[2]:
                a.views[c] = v
        for c, v in b.gallery.items():
            a.gallery[c] = (a.gallery.get(c, []) + v)[:P["gallery"]]
        if a.cross is None:
            a.cross = b.cross
        if b.t >= a.t and b.pos is not None:
            a.pos, a.spread = b.pos, b.spread
        a.t = max(a.t, b.t)
        a.n += b.n
        self.alias[drop] = keep
        if self.ledger is not None:
            self.ledger.join(keep, drop)
        for k in [k for k in self.together if drop in k]:
            other = k[0] if k[1] == drop else k[1]
            frames = self.together.pop(k)
            if other != keep:
                key = tuple(sorted((keep, other)))
                self.together[key] = sorted(self.together.get(key, []) + frames)[-8:]
        if drop in self.slot:
            kx, ky = self._slot(keep), self.slot.pop(drop)
            self.views[kx] += self.views[ky]
            self.views[:, :, kx] += self.views[:, :, ky]
        for scores, _ in self.memory.values():
            if drop in scores:
                scores[keep] = max(scores.pop(drop), scores.get(keep, -9))
        out[out == drop] = keep
        self.chooser.merge(keep, drop)
        self._drop(drop)

    @staticmethod
    def _alike(x, y):
        """Aynı kameralardaki görünüş benzerliği (yeterli net kare yoksa None)."""
        s = [float(np.mean(np.stack(x.gallery[c]) @ np.stack(y.gallery[c]).T)) for c in x.gallery
             if c in y.gallery and min(len(x.gallery[c]), len(y.gallery[c])) >= P["gallery_min"]]
        return float(np.mean(s)) if s else None

    def _drop(self, g):
        del self.people[g]
        for store in (self.close, self.together, self.near):
            for k in [k for k in store if g in k]:
                del store[k]

    def _forget(self):
        """Uzun çalışmada en eski görülen kişiler ve artık görülmeyen izler unutulur."""
        for x in sorted(self.people.values(), key=lambda x: x.t)[:MAX_PEOPLE // 4]:
            self._drop(x.id)
            self.slot.pop(x.id, None)
            self.shown.pop(x.id, None)
            self.chooser.people.pop(x.id, None)
        old = [k for k, f in self.seen.items() if self.f - f > 3000]
        for store in (self.memory, self.last, self.seen, self.held, self.chooser.track, self.chooser.history):
            for k in old:
                store.pop(k, None)


class Hold:
    """Bir izin ekrandaki numarası, yenisi HOLD görünür kare ısrar etmeden değişmez."""

    def __init__(self, resolve):
        self.resolve, self.shown, self.want = resolve, {}, {}

    def __call__(self, o, numbers):
        out = numbers.copy()
        cams, tracks = o[:, ObsCol.CAM].astype(int), o[:, ObsCol.LOCAL].astype(int)
        for c in np.unique(cams):
            ix = np.flatnonzero(cams == c)
            for i in ix:
                key, g = (c, tracks[i]), int(numbers[i])
                held = self.shown.get(key)
                held = self.resolve(held) if held is not None else g
                if held == g:
                    self.want.pop(key, None)
                    continue
                w = self.want.get(key)
                count = w[1] + 1 if w and w[0] == g else 1
                self.want[key] = g, count
                out[i] = g if count >= HOLD else held
            for i in ix:
                if out[i] != numbers[i] and any(j != i and out[j] == out[i] == numbers[j] for j in ix):
                    out[i] = numbers[i]
            for i in ix:
                self.shown[c, tracks[i]] = int(out[i])
        return out


class Delay:
    """Yayın LOOK kare geriden geldiği için bir karenin numarası, kendisinden LOOK kare sonrasına kadar olan takip
    çıktısıyla seçilir."""

    def __init__(self, resolve):
        self.redrawn = {}
        self.resolve, self.frames, self.shown, self.done = resolve, [], {}, 0
        self.proof, self.trusted = {}, set()

    def add(self, frame, o, numbers, ia, ib, result, weight):
        key = o[:, ObsCol.CAM].astype(np.int64) * 10 ** 8 + o[:, ObsCol.LOCAL].astype(np.int64)
        w = (weight + .1) * np.where(result == 1, 1., np.where(result == -1, -DELAY_CONTRA, 0.))
        clear, seen = o[:, ObsCol.VIS] > .5, o[:, ObsCol.VIS] > GHOST_SEEN
        self.frames.append((frame, key, np.array(numbers, int), key[ia], key[ib], w, clear, seen))

    def repair(self, frame, o, numbers, traded):
        """Takip, iki kişinin bir kamerada karışmış olduğunu anlayıp numaralarını değiştirdiyse, en çok örtüştükleri
        kareden bu yana henüz yayınlanmamış karelerde de değiştirir: yanlış numara ekrana hiç çıkmaz."""
        for x, y, c, age in traded:
            tracks = {int(numbers[i]): c * 10 ** 8 + int(o[i, ObsCol.LOCAL])
                      for i in np.flatnonzero(o[:, ObsCol.CAM] == c) if int(numbers[i]) in (x, y)}
            seen = bool(tracks)
            if not seen:
                for past, key, given, *_ in reversed(self.frames):
                    if frame - past > GONE or tracks:
                        break
                    tracks = {n: int(t) for t, n in zip(key, map(self.resolve, map(int, given)))
                              if t // 10 ** 8 == c and n in (x, y)}
                tracks = {{x: y, y: x}[n]: t for n, t in tracks.items()}
            for past, key, given, *_ in reversed(self.frames):
                if past <= self.done or frame - past >= age:
                    break
                change = [(np.flatnonzero(key == tracks[a]), a, b) for a, b in ((x, y), (y, x)) if a in tracks]
                if any(len(i) and (past, int(key[i[0]])) in self.redrawn for i, *_ in change):
                    continue
                change = [(i[0], a) for i, a, b in change if len(i) and self.resolve(int(given[i[0]])) == b]
                if not change:
                    if seen:
                        break
                    continue
                seen = True
                for i, a in change:
                    given[i] = a

    def redraw(self, wrong):
        """Açık görünen kutuda x yazıyor ama kişi y (People._clear_mistakes)."""
        self.redrawn = {k: g for k, g in self.redrawn.items() if k[0] > self.done}
        for (c, track), x, y, nobody, missing in wrong:
            for past, key, given, *_ in self.frames:
                if past <= self.done:
                    continue
                here = np.flatnonzero(np.asarray(key) // 10 ** 8 == c)
                names = {int(i): self.resolve(int(given[i])) for i in here}
                box = [i for i in here if key[i] == c * 10 ** 8 + track and names[int(i)] in (x, y)]
                if not box:
                    continue
                shown = set(names.values())
                if names[int(box[0])] == x:
                    given[box[0]] = y
                    self.redrawn[past, int(key[box[0]])] = y
                    shown.discard(x)
                    for i in here:
                        if names[int(i)] == y:
                            given[i] = x
                            shown.add(x)
                            self.redrawn[past, int(key[i])] = x
                for i in here:
                    if names[int(i)] in nobody:
                        g = x if x not in shown else missing if missing not in shown else 0
                        given[i] = 0 if g is None else g
                        self.redrawn[past, int(key[i])] = int(given[i])
                        shown.add(g)

    def take(self, last, end=False):
        """Numarası artık kesinleşen kareler: [(kare, numaralar)]. last: takip edilen son kare."""
        out = []
        for frame, key, *_ in list(self.frames):
            if frame <= self.done:
                continue
            if frame + LOOK > last and not end:
                break
            out.append((frame, self._solve(frame, key)))
            self.done = frame
            while self.frames and self.frames[0][0] <= frame - LOOK:
                self.frames.pop(0)
        return out

    def _solve(self, frame, key):
        if not len(key):
            return np.zeros(0, int)
        window = [x for x in self.frames if frame - LOOK <= x[0] <= frame + LOOK]
        tracks, t = np.unique(np.concatenate([x[1] for x in window]), return_inverse=True)
        raw, r = np.unique(np.concatenate([x[2] for x in window]), return_inverse=True)
        ids, g = np.unique(np.array([self.resolve(int(v)) for v in raw])[r], return_inverse=True)
        votes = np.zeros((len(tracks), len(ids)))
        np.add.at(votes, (t, g), 1.)
        for i, k in enumerate(tracks.tolist()):
            held = self.shown.get(k)
            if held is not None:
                votes[i, ids == self.resolve(held)] += DELAY_STICK
        links = np.zeros((len(tracks), len(tracks)))
        np.add.at(links, (np.searchsorted(tracks, np.concatenate([x[3] for x in window])),
                          np.searchsorted(tracks, np.concatenate([x[4] for x in window]))),
                  np.concatenate([x[5] for x in window]))
        links += links.T
        label, now = votes.argmax(1), np.searchsorted(tracks, key)
        cam = key // 10 ** 8
        for _ in range(4):
            one = np.zeros_like(votes)
            one[np.arange(len(tracks)), label] = 1
            score = votes + DELAY_LINK * np.clip(links @ one, -60, 60)
            new = score.argmax(1)
            for c in np.unique(cam):
                k = now[cam == c]
                a, b = linear_sum_assignment(-score[k])
                new[k[a]] = b
            if (new == label).all():
                break
            label = new
        out = ids[label[now]]
        self.shown.update(zip(key.tolist(), out.tolist()))
        if len(self.shown) > 5000:
            self.shown = dict(list(self.shown.items())[-2500:])
        out = self._hide_ghosts(frame, key, out, window, tracks, ids[label])
        fixed = {i: self.resolve(g) if g else 0 for i, k in enumerate(key.tolist())
                 for g in [self.redrawn.get((frame, k))] if g is not None}
        for i, g in fixed.items():
            clash = [j for j in np.flatnonzero((cam == cam[i]) & (out == g)) if j not in fixed] if g else []
            if not clash:
                out[i] = g
        return out

    def _hide_ghosts(self, frame, key, out, window, tracks, number):
        """tracks, number: penceredeki izler ve seçilen numaraları. Dönüş: kanıtı yetmeyen numaraların yerine 0."""
        self.trusted = {self.resolve(g) for g in self.trusted}
        unsure = set(out.tolist()) - self.trusted
        if not unsure:
            return out
        proof = {g: np.zeros(3, int) for g in unsure}
        for g, n in self.proof.items():
            if self.resolve(g) in proof:
                proof[self.resolve(g)] += n
        for f, k, given, a, b, w, clear, seen in window:
            if f < frame:
                continue
            given = np.array([self.resolve(int(g)) for g in given])
            own, ga, gb = number[np.searchsorted(tracks, k)], number[np.searchsorted(tracks, a)], number[np.searchsorted(tracks, b)]
            same = (w > 0) & (ga == gb)
            agreed = np.isin(k, np.concatenate([a[same], b[same]]))
            for g in unsure:
                mine = (own == g) & (given == g)
                n = np.array([(mine & agreed).sum(), (mine & clear).sum(), (mine & seen).sum()])
                proof[g] += n
                if f == frame:
                    self.proof[g] = self.proof.get(g, 0) + n
        for g, n in proof.items():
            if (n >= (GHOST_AGREE, GHOST_CLEAR, GHOST_BOXES)).any():
                self.trusted.add(g)
                self.proof.pop(g, None)
        return np.where(np.isin(out, list(self.trusted)), out, 0)


class LivePeople:
    """Kare kare çalışan bütün. update -> (anlık, kesin), ikisi de [(kare, numaralar)]."""

    def __init__(self, cams, projections, models):
        self.cams = list(cams)
        self.camera_model, person_model, judge = models
        self.trackers = {}
        self.people = People(cams, projections, person_model, judge)
        self.hold, self.delay = Hold(self.resolve), Delay(self.resolve)
        self.buffer, self.ready = [], False

    def resolve(self, g):
        while g in self.people.alias:
            g = self.people.alias[g]
        return g

    def _prepare(self, frame, obs, kpts, emb, rows):
        """Kamera izleri ve çift kanıtının kutu sıraları."""
        o = np.array(obs, float).reshape(-1, len(ObsCol))
        kp = np.asarray(kpts, np.float32)
        emb = np.asarray(emb, np.float32)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9) if len(o) else emb
        index = {(int(r[ObsCol.CAM]), int(r[ObsCol.LOCAL])): i for i, r in enumerate(o)}
        ia = np.array([index[int(r[RowCol.CAM_A]), int(r[RowCol.LOCAL_A])] for r in rows], int)
        ib = np.array([index[int(r[RowCol.CAM_B]), int(r[RowCol.LOCAL_B])] for r in rows], int)
        for c in self.cams:
            k = np.flatnonzero(o[:, ObsCol.CAM] == c)
            if len(k):
                if c not in self.trackers:
                    self.trackers[c] = CameraTracker(self.camera_model, emb.shape[1])
                o[k, ObsCol.LOCAL] = self.trackers[c].update(frame, o[k, 3:7], kp[k], emb[k], o[k, ObsCol.VIS],
                                                             o[k, ObsCol.IOU])
        rows = np.asarray(rows, float).reshape(-1, len(RowCol))
        return o, emb, ia, ib, rows[:, RowCol.RESULT], rows[:, RowCol.WEIGHT], rows[:, [RowCol.X, RowCol.Y]]

    def update(self, frame, seconds, obs, kpts, emb, rows):
        item = self._prepare(frame, obs, kpts, emb, rows)
        if self.ready:
            quick = [(frame, self._publish(frame, item, self.people.update(seconds, *item)))]
        else:
            self.buffer.append((frame, seconds, item))
            quick = self._start() if len(self.buffer) >= WARM else []
        return quick, self.delay.take(frame)

    def flush(self):
        """Kesit bitti: bekleyen kareler."""
        quick = self._start() if self.buffer else []
        return quick, self.delay.take(0, end=True)

    def _publish(self, frame, item, numbers):
        o, _, ia, ib, result, weight, _ = item
        self.delay.repair(frame, o, numbers, self.people.traded)
        self.people.traded = []
        self.delay.redraw(self.people.redraw)
        self.people.redraw = []
        self.delay.add(frame, o, numbers, ia, ib, result, weight)
        return self.hold(o, numbers)

    def _start(self):
        """Açılış karelerini birlikte çözer."""
        frames, start, span = self.buffer, self.buffer[0][1], self.buffer[-1][1] - self.buffer[0][1]
        self.people.warming = True
        found = []
        for left in range(WARM_PASSES - 1, -1, -1):
            shift = start - 2 * left * span
            for _, t, item in frames[:0:-1]:
                self.people.update(shift - (t - start), *item)
            for _, t, item in frames if left == 0 else frames[:-1]:
                g = self.people.update(shift + (t - start), *item)
                if left == 0:
                    found.append(g)
        self.people.warming, self.ready, self.buffer = False, True, []
        return [(f, self._publish(f, item, np.array([self.resolve(int(g)) for g in gs], int)))
                for (f, _, item), gs in zip(frames, found)]
