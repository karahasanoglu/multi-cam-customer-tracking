import json

import cv2
import numpy as np

from cafe import config


def validate(data, size=None, *, legacy=False, previous=()):
    """Validate editor input and give legacy tables their original IDs."""
    saved_size = data.get("image_size")
    if saved_size is not None:
        if (not isinstance(saved_size, list) or len(saved_size) != 2
                or any(type(v) is not int or v <= 0 for v in saved_size)):
            raise ValueError("Geçersiz bölge görüntü boyutu")
        if size and tuple(saved_size) != tuple(size):
            raise ValueError(f"Bölge boyutu {saved_size}, görüntü boyutu {size}")
    ids = set()
    ordinal = 0
    for zone in data["zones"]:
        kind = zone["type"]
        pts = np.asarray(zone["points"], dtype=np.float32)
        if kind not in config.ZONE_COLORS or pts.shape != (4, 2) or not np.isfinite(pts).all():
            raise ValueError(f"Geçersiz bölge: {kind}")
        unchanged = any(z["type"] == kind and z["points"] == zone["points"] for z in previous)
        if cv2.contourArea(cv2.convexHull(pts)) <= 0 or not (legacy or unchanged or cv2.isContourConvex(pts)):
            raise ValueError(f"{kind}: köşeleri sırayla girilmiş dışbükey dörtgen gerekli")
        if kind == "table":
            ordinal += 1
            tid = zone.setdefault("id", ordinal)
            if type(tid) is not int or tid <= 0 or tid in ids:
                raise ValueError(f"Geçersiz veya yinelenen masa numarası: {tid}")
            ids.add(tid)
    return data


def load(path, size):
    areas = {}
    if path is None:
        return areas
    data = validate(json.loads(path.read_text(encoding="utf-8")), size, legacy=True)
    for zone in data["zones"]:
        points = cv2.convexHull(np.array(zone["points"], dtype=np.float32)).reshape(-1, 2)
        if zone["type"] == "table":
            areas.setdefault("table", {})[zone["id"]] = points
        else:
            areas.setdefault(zone["type"], []).append(points)
    return areas


def box_poly(box):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)


def overlap(box, poly):
    """Kutunun çokgenle kesişen alanının kutu alanına oranı."""
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
    inter, _ = cv2.intersectConvexConvex(box_poly(box), poly)
    return inter / area


def contains(poly, point):
    return cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False) >= 0


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def in_mirror(zones, box):
    """Kutunun merkezi aynanın içindeyse tespit bir yansımadır."""
    return any(contains(p, center(box)) for p in zones.get("mirror", []))


def behind_counter(zones, box):
    """Kasanın arkasındaki kişi: kutusu kasaya değiyor, kasanın uzak kenarının üstüne taşıyor ve alt kenarı kasanın ön
    kenarından çok aşağı inmiyor. Kasanın önündeki müşterinin ayakları ön kenarın çok altında kalır. Bacak keypoint'lerine
    bakılmaz: pose modeli kasanın kapattığı bacakları da yüksek güvenle tahmin ediyor."""
    return any(overlap(box, p) >= config.COUNTER_MIN_OVERLAP and box[1] < p[:, 1].min()
               and box[3] <= p[:, 1].max() + config.COUNTER_BEHIND_MARGIN * (p[:, 1].max() - p[:, 1].min())
               for p in zones.get("counter", []))


def is_staff(zones, box):
    """Personel bölgesindeki ya da kasanın arkasındaki kişi. Kutu merkezi bir masanın içindeyse kasa arkası sayılmaz:
    bar masası aynı zamanda kasa olarak çizildiğinde (E mekânı) barda oturan müşteri personel sanılırdı; oradaki
    personeli mekânın personel kaydı (cafe/multicam/staff.py) ayırır."""
    point = center(box)
    at_table = any(table_dist(p, point) == 0 for p in zones.get("table", {}).values())
    return (any(overlap(box, p) >= config.STAFF_MIN_OVERLAP for p in zones.get("staff", []))
            or (behind_counter(zones, box) and not at_table))


def legs_hidden(kpts):
    return kpts is None or (kpts[11:17, 2] >= config.KPT_CONF_THR).sum() <= 1


def at_counter(zones, box):
    return any(overlap(box, p) >= config.COUNTER_MIN_OVERLAP for p in zones.get("counter", []))


def head_y(kpts):
    """Burun, göz ve kulakların ortalama y'si; hiçbiri görünmüyorsa None."""
    v = kpts[:5, 2] >= config.KPT_CONF_THR
    return float(kpts[:5, 1][v].mean()) if v.any() else None


def table_dist(poly, point):
    """Noktanın masa çokgenine uzaklığı (içindeyse 0)."""
    return max(-cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), True), 0.0)


def table_of(zones, box):
    """Kutu merkezine en yakın masanın numarası (1'den başlar); masa TABLE_MAX_DIST'ten uzaksa None. Kutu örtüşmesi
    kullanılmaz: eğik açıda oturan kişinin kutusu önündeki masaya taşıyor."""
    tables = zones.get("table", [])
    if not tables:
        return None
    point = center(box)
    best = min(tables, key=lambda tid: table_dist(tables[tid], point))
    return best if table_dist(tables[best], point) <= config.TABLE_MAX_DIST * (box[3] - box[1]) else None


class TableState:
    """Tek bir track'in masası. Sitting olan kişi en yakın masaya girer; sonra duruştan bağımsız olarak masada kalır.
    Kalkmış sayılması için Standing iken ayağının TABLE_LEAVE_MOVE kadar uzaklaşması ya da kafasının TABLE_LEAVE_RISE
    kadar yükselmesi, veya leave_frames kare boyunca hiçbir masaya yakın olmaması gerekir."""

    def __init__(self, leave_frames):
        self.leave_frames = leave_frames
        self.table, self.away, self.seat, self.head = None, 0, None, None

    def __call__(self, zones, box, kpts, posture, recheck=False):
        foot, h, head = np.array([(box[0] + box[2]) / 2, box[3]]), box[3] - box[1], head_y(kpts)
        if recheck and self.table is not None:
            if table_dist(zones["table"][self.table], center(box)) > config.TABLE_MAX_DIST * h:
                self.table, self.away = None, 0
        if self.table is None:
            if posture == "Sitting":
                self.table = table_of(zones, box)
                self.seat, self.head = (foot, h), head
            return self.table
        if posture == "Sitting":
            self.seat = (foot, h)
            self.head = head if head is not None else self.head
        elif (np.linalg.norm(foot - self.seat[0]) >= config.TABLE_LEAVE_MOVE * self.seat[1]
              or (head is not None and self.head is not None
                  and self.head - head >= config.TABLE_LEAVE_RISE * self.seat[1])):
            self.table, self.away = None, 0
            return None
        if table_dist(zones["table"][self.table], center(box)) > config.TABLE_MAX_DIST * h:
            other = table_of(zones, box)
            if other is None:
                self.away += 1
                if self.away >= self.leave_frames:
                    self.table, self.away = None, 0
                return self.table
            self.table = other
        self.away = 0
        return self.table


class TableOccupancy:
    """Masada oturan biri varsa masa dolu; son kişi gittikten sonra empty_frames kare daha dolu sayılır."""

    def __init__(self, tables, empty_frames):
        self.empty_frames = empty_frames
        self.since = dict.fromkeys(tables, empty_frames)

    def __call__(self, tables):
        occupancy = {}
        for tid, age in self.since.items():
            count = tables.count(tid)
            self.since[tid] = 0 if count else age + 1
            occupancy[tid] = (self.since[tid] < self.empty_frames, count)
        return occupancy


def draw(img, zones, occupancy=None):
    for kind, polys in zones.items():
        for i, p in (polys.items() if kind == "table" else enumerate(polys)):
            color = config.ZONE_COLORS[kind]
            if kind == "table" and occupancy:
                color = config.TABLE_COLORS[occupancy[i][0]]
            cv2.polylines(img, [p.astype(np.int32)], True, color, 2, cv2.LINE_AA)
    if occupancy:
        for i, (full, n) in occupancy.items():
            p = zones["table"][i]
            text = f"Masa {i}: " + (f"dolu ({n})" if full else "bos")
            x, y = int(p[:, 0].mean()), int(p[:, 1].mean())
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x - w // 2 - 3, y - h - 3), (x + w // 2 + 3, y + 5), config.TABLE_COLORS[full], -1)
            cv2.putText(img, text, (x - w // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
