"""Mekân başına personel kaydı: personel görünüşüyle bir kez kaydedilir, her koşuda görünüşü uyan kimlik personel sayılır.

Kayıt: scenes/<mekân>/staff.json. Her personel için kamera başına bir görünüş vektörü (ReID, birim uzunluk) tutulur;
aynı kişi başka koşulardan da eklenebilir (örnek listesi büyür). Bir koşudaki her ortak kimliğin kamera başına
ortalama görünüşü çıkarılır (yalnız temiz, örtüşmesiz kırpıntılar: kanıttaki `clean`) ve kayıtla aynı kameradaki
vektöre kosinüsle karşılaştırılır; kameralar arası medyan skor eşiği geçen ve kayıttaki diğer personelden çok
müşterilere benzemeyen kimlik personeldir. Aynı kamera açısının görünüşü karşılaştırıldığı için kamera açısı
değişen dönemlerde personel yeniden kaydedilmelidir.

Kayıt ve eşik denetimi: python -m cafe.tools.staff_tool"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from cafe import config
from cafe.tracking import zones

THRESHOLD = 0.80  # kameralar arası medyan kosinüs; cafe.tools.staff_tool check ile sınanır
MIN_CLEAN = 5     # bir kameradaki ortalamaya en az bu kadar temiz kırpıntı


def venue_of(seq):
    return config.seq_config(seq, "x").parent.parent.name


def registry_path(venue):
    return config.SCENES / venue / "staff.json"


def load_registry(venue):
    path = registry_path(venue)
    if not path.is_file():
        return {"venue": venue, "threshold": THRESHOLD, "people": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(registry):
    path = registry_path(registry["venue"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def _unit(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def prototypes(evidence, ids):
    """ids: frame, camera, local_id, global_id sütunlu tablo. Dönüş {gid: {kamera: (birim vektör, örnek sayısı)}}."""
    ids = ids.dropna(subset=["global_id"])
    lookup = dict(zip(zip(ids.frame.astype(int), ids.camera.astype(int), ids.local_id.astype(int)),
                      ids.global_id.astype(int)))
    sums = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    for (cam, local), items in evidence.clean.items():
        for frame, emb in items:
            gid = lookup.get((int(frame), int(cam), int(local)))
            if gid is None:
                continue
            slot = sums[gid][int(cam)]
            slot[0] += 1
            slot[1] = slot[1] + _unit(emb)
    return {gid: {c: (_unit(s), n) for c, (n, s) in cams.items() if n >= MIN_CLEAN} for gid, cams in sums.items()}


def run_prototypes(run):
    """Bir çıktı klasörünün kimlik görünüşleri (evidence.npz + tracks.csv)."""
    from cafe.multicam import tracklet_ids
    run = Path(run)
    evidence = tracklet_ids.Evidence.load_run(run)
    tracks = pd.read_csv(run / "tracks.csv", usecols=["frame", "camera", "local_id", "global_id"])
    return prototypes(evidence, tracks)


def score(proto, person):
    """Bir kimliğin kayıttaki bir personele benzerliği: (kameralar arası medyan kosinüs, ortak kamera sayısı)."""
    per_cam = []
    for c, (vec, _) in proto.items():
        samples = [np.asarray(s[str(c)]) for s in person["samples"] if str(c) in s]
        if samples:
            per_cam.append(max(float(vec @ s) for s in samples))
    return (float(np.median(per_cam)) if per_cam else 0.0), len(per_cam)


def scores(protos, registry):
    """{gid: [(personel adı, skor, kamera sayısı)]}, skor sırasıyla."""
    return {gid: sorted(((p["name"], *score(proto, p)) for p in registry["people"]), key=lambda x: -x[1])
            for gid, proto in protos.items()}


def detect(protos, registry):
    """Personel sayılan kimlikler: {gid: {"name", "score", "cams"}}."""
    threshold = registry.get("threshold", THRESHOLD)
    found = {}
    for gid, ranked in scores(protos, registry).items():
        if ranked and ranked[0][1] >= threshold and ranked[0][2] > 0:
            name, s, n = ranked[0]
            found[int(gid)] = {"name": name, "score": round(s, 3), "cams": n}
    return found


def register(registry, name, proto, source):
    """Kimliğin kamera görünüşlerini `name` adlı personele örnek olarak ekler."""
    sample = {str(c): [round(float(x), 5) for x in vec] for c, (vec, _) in proto.items()}
    if not sample:
        raise ValueError(f"{source}: kimliğin hiçbir kamerada {MIN_CLEAN} temiz kırpıntısı yok")
    for person in registry["people"]:
        if person["name"] == name:
            person["samples"].append(sample)
            person["sources"].append(source)
            return person
    person = {"name": name, "samples": [sample], "sources": [source]}
    registry["people"].append(person)
    return person


def _cells(rows, mask):
    """(kare, kamera) kümesi."""
    return set(zip(rows.frame.to_numpy()[mask].tolist(), rows.camera.to_numpy()[mask].tolist()))


def consolidate(rows, gid, behind, names, evidence, registry, max_conflict=0.05):
    """Bir personelin tek kimliği olsun. rows: frame, camera, local_id (gid ile aynı sırada); gid: ortak kimlikler
    (0 = kimliksiz); behind: satır kasa arkasında / personel bölgesinde mi; names: {personel kimliği: ad}.
    1. Aynı adı taşıyan personel kimlikleri (kayıttaki aynı kişi ya da hepsi "kasa arkası") birleşir: aynı kamerada aynı
       karede ikisi birden görünmüyorsa (en çok max_conflict oranında) aynı kişinin başka kameralardaki parçalarıdır
       (A: kasiyer cam1'de uzaktan G1, cam2'de yakından G12).
    2. Kimliksiz kalmış yerel izler personele katılır: kayıttaki personelin o kameradaki görünüşüne uyan (E cam18: barda
       kadrajın kenarında kesik görünen bar personeli) ya da tek bir kasa arkası personeli varken kasa arkasında duran iz.
    Dönüş: (yeni kimlikler, rapor)."""
    gid = np.asarray(gid).copy()
    behind = np.asarray(behind, bool)
    report = {"merged": [], "adopted": [], "dropped": []}
    people = {p["name"]: p for p in registry.get("people", [])}
    keys_all = list(zip(rows.camera.to_numpy().tolist(), rows.local_id.to_numpy().tolist()))
    # kayıttaki personel önce; kasa arkası kuralıyla bulunan (kayıtta adı olmayan) kimlik herhangi bir personele katılabilir
    order = sorted((int(g) for g in names), key=lambda g: (names[g] not in people, -(gid == g).sum()))
    final = {}
    for g in order:
        cells = _cells(rows, gid == g)
        for k, name in final.items():
            if names[g] != name and names[g] in people:
                continue
            both = cells & _cells(rows, gid == k)
            if len(both) > max_conflict * max(1, min(len(cells), (gid == k).sum())):
                continue
            # aynı kamerada aynı anda iki kutu: çakışan iki yerel iz parçasından kısa olanı kimliksiz bırakılır
            size = Counter(key for key, m in zip(keys_all, (gid == g) | (gid == k)) if m)
            at = defaultdict(list)
            for key, f, m in zip(keys_all, rows.frame.to_numpy().tolist(), (gid == g) | (gid == k)):
                if m and (f, key[0]) in both:
                    at[f, key[0]].append(key)
            clash = {min(set(ks), key=lambda x: size[x]) for ks in at.values() if len(set(ks)) > 1}
            for i in np.flatnonzero((gid == g) | (gid == k)):
                gid[i] = 0 if keys_all[i] in clash else k
            report["merged"].append((g, k))
            report["dropped"] += sorted(clash)
            break
        else:
            final[g] = names[g]
    threshold = registry.get("threshold", THRESHOLD)
    counter_ids = [g for g, name in final.items() if name not in people]
    unassigned = gid == 0
    keys = pd.Series(list(zip(rows.camera.to_numpy(), rows.local_id.to_numpy())))
    for (c, local), idx in keys[unassigned].groupby(keys[unassigned]).groups.items():
        idx = np.asarray(idx)
        candidate = None
        items = evidence.clean.get((int(c), int(local)), [])
        if len(items) >= MIN_CLEAN // 2 + 1:
            vec = _unit(np.mean([_unit(e) for _, e in items], axis=0))
            best = max(((max((float(vec @ np.asarray(s[str(c)])) for s in people[name]["samples"] if str(c) in s),
                             default=0.0), g) for g, name in final.items() if name in people), default=(0.0, None))
            if best[0] >= threshold:
                candidate = best[1]
        if (candidate is None and len(counter_ids) == 1 and len(idx) >= config.STAFF_MIN_FRAMES
                and behind[idx].mean() >= config.STAFF_MIN_RATIO):
            candidate = counter_ids[0]
        if candidate is None:
            continue
        mask = np.zeros(len(gid), bool)
        mask[idx] = True
        if len(_cells(rows, mask) & _cells(rows, gid == candidate)) <= max_conflict * len(idx):
            gid[idx] = candidate
            report["adopted"].append((int(c), int(local), int(candidate), len(idx)))
    report["staff"] = sorted(final)
    return gid, report


def zone_observations(rows, seq, size=(1920, 1080)):
    """Çizilmiş personel bölgesinde görülen (kamera, yerel id, kare) gözlemleri; kimlik adımı bunları masada oturan izlerle
    birleştirmez ve görünüşe göre bölmez (tracklet_ids.staff_cannot, staff_tracks). rows: frame, camera, local_id, x1, y1,
    x2, y2 sütunlu ham görüntü kutuları (bölgeler ham görüntüye çizilir; kanıttaki kutular lensi düzeltilmiş olduğu için
    kullanılmaz). Kasa arkası kullanılmaz: D, B ve E'de kasa arkası izleri bu kurallara katılınca kimlikler bozuluyordu."""
    areas, out = {}, set()
    for f, c, l, x1, y1, x2, y2 in zip(rows.frame, rows.camera, rows.local_id, rows.x1, rows.y1, rows.x2, rows.y2):
        c = int(c)
        if c not in areas:
            path = config.zones_path(seq, c)
            areas[c] = zones.load(path, size).get("staff", []) if path.is_file() else []
        if areas[c] and any(zones.overlap((x1, y1, x2, y2), p) >= config.STAFF_MIN_OVERLAP for p in areas[c]):
            out.add((c, int(l), int(f)))
    return out


PIECE_FAR_M = 15.0  # aynı karelerde kesin parçaya medyan uzaklığı bundan fazla olan parça başka kişidir. Baş noktası
                    # izdüşümü kasa arkasında 5-7 m yanılabiliyor (A cam01, C cam10: gerçek personel 4.7-6.9 m), müşteri
                    # parçaları 27-110 m (B_s04); arada eşik yok, yalnız bu açık fark kullanılır
PIECE_AT_COUNTER = 0.5  # personel parçası karelerinin en az bu oranında kasa / personel bölgesiyle örtüşür (ölçülen:
                        # gerçek personel parçaları 0.95-1.0, kadraj kenarındaki müşteri 0.0); bölgesi olmayan kamerada bakılmaz
HEAD_M = 1.6        # zemin konumu baş noktasından (bacaklar kasanın arkasında kapanır); ayakta kişinin baş yüksekliği


def _like(evidence, c, local, frames, person):
    """Parçanın o kameradaki temiz kırpıntılarının kayıttaki personele benzerliği; ölçülemiyorsa (az kırpıntı, kayıtta
    o kameradan örnek yok) None."""
    embs = [_unit(e) for f, e in evidence.clean.get((int(c), int(local)), []) if int(f) in frames]
    if len(embs) < MIN_CLEAN or person is None or not any(str(int(c)) in x for x in person["samples"]):
        return None
    return score({int(c): (_unit(np.sum(embs, 0)), len(embs))}, person)[0]


def refine(run):
    """Personel kararını kamera parçası (kamera, yerel iz) başına doğrular ve aynadaki tespitleri atar; tracks.csv ve
    run.json yerinde güncellenir. Kameralar arası birleştirme personelin kimliğine başka kameralardaki müşteri
    parçalarını ya da aynadaki yansımayı bağlayabiliyor; kimlik personel olunca bunlar da personel görünüyordu.
    Kesin parça: görünüşü kayıttaki personele en çok uyan parça (kayıtsız "kasa arkası" personelde en uzun parça).
    Görünüşü o kamerada kayda uyan parça personel kalır. Diğer parça personelden ayrılır ve kendi kimliğini alır (müşteri): o kamerada görünüşü ölçülebiliyor ve kayda
    uymuyorsa, o kameranın kasa / personel bölgesiyle karelerinin çoğunda örtüşmüyorsa ya da aynı karelerde zemin
    konumu kesin parçadan PIECE_FAR_M'den uzaksa. Kasa arkası kuralına bakılmaz:
    uzak kamerada kasanın önündeki müşteri de kasa arkasında görünüyor.
    Merkezi ayna bölgesinde olan satırlar (çizimi sonradan eklenmiş ayna) silinir. Dönüş: rapor."""
    from cafe.multicam import tracklet_ids
    from cafe.multicam.camera_model import load_sequence_rig
    run = Path(run)
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    seq, cams = info["sequence"], info["cameras"]
    sizes = {int(c): s for c, s in json.loads((run / "evidence_meta.json").read_text(encoding="utf-8"))["sizes"].items()}
    areas = {c: zones.load(config.zones_path(seq, c), sizes[c]) for c in cams}
    tracks = pd.read_csv(run / "tracks.csv")
    boxes = tracks[["x1", "y1", "x2", "y2"]].to_numpy(float)
    mirror = np.array([zones.in_mirror(areas[c], b) for c, b in zip(tracks.camera, boxes)], bool)
    tracks = tracks[~mirror].reset_index(drop=True)
    report = {"mirror_rows": int(mirror.sum()), "detached": []}

    names = {int(g): v["name"] for g, v in (info.get("staff") or {}).items()}
    # aynı personele eşleşen kimlikler tek kimlik olur (aynı kamerada aynı karede ikisi birden görünmüyorsa)
    report["merged"] = []
    for name in set(names.values()):
        group = sorted((g for g, n in names.items() if n == name), key=lambda g: -(tracks.global_id == g).sum())
        for g in group[1:]:
            base = _cells(tracks, (tracks.global_id == group[0]).to_numpy())
            mine = _cells(tracks, (tracks.global_id == g).to_numpy())
            if len(base & mine) > 0.05 * max(1, min(len(base), len(mine))):
                continue
            tracks.loc[tracks.global_id == g, "global_id"] = group[0]
            report["merged"].append([g, group[0]])
            info["staff"].pop(str(g), None)
            names.pop(g)
    if names:
        registry = load_registry(venue_of(seq))
        people = {p["name"]: p for p in registry["people"]}
        threshold = registry.get("threshold", THRESHOLD)
        evidence = tracklet_ids.Evidence.load_run(run)
        rig = load_sequence_rig(config.seq_config(seq, "cameras"), config.seq_config(seq, "tables"), seq, cams, sizes)
        head = np.zeros((len(tracks), 2))
        for c, idx in tracks.groupby("camera").groups.items():
            r = tracks.loc[idx]
            head[idx] = rig.cameras[int(c)].to_plan(np.c_[(r.x1 + r.x2) / 2, r.y1], HEAD_M)
        tracks["_hx"], tracks["_hy"] = head[:, 0], head[:, 1]
        next_id = int(tracks.global_id.max()) + 1
        for g, name in names.items():
            person = people.get(name)
            pieces = dict(list(tracks[tracks.global_id == g].groupby(["camera", "local_id"])))
            if not pieces:
                continue
            like = {k: _like(evidence, k[0], k[1], set(p.frame.astype(int)), person) for k, p in pieces.items()}
            anchor = max(pieces, key=lambda k: (like[k] or 0.0, len(pieces[k])))
            at = pieces[anchor].groupby("frame")[["_hx", "_hy"]].median()
            for k, p in pieces.items():
                if k == anchor or (like[k] is not None and like[k] >= threshold):
                    continue  # görünüşü kayda uyan parça personeldir (uzak kamerada izdüşüm bozuk olabilir)
                m = p.join(at, on="frame", rsuffix="_a").dropna(subset=["_hx_a"])
                near = float(np.hypot(m._hx - m._hx_a, m._hy - m._hy_a).median()) if len(m) else np.nan
                a = areas[int(k[0])]
                counter = None
                if a.get("counter") or a.get("staff"):
                    counter = float(np.mean([zones.at_counter(a, b) or any(
                        zones.overlap(b, q) >= config.STAFF_MIN_OVERLAP for q in a.get("staff", []))
                        for b in p[["x1", "y1", "x2", "y2"]].to_numpy(float)]))
                if not ((like[k] is not None and like[k] < threshold) or near > PIECE_FAR_M
                        or (counter is not None and counter < PIECE_AT_COUNTER)):
                    continue
                tracks.loc[p.index, "global_id"] = next_id
                report["detached"].append({"from": g, "to": next_id, "camera": int(k[0]), "local_id": int(k[1]),
                                           "rows": len(p), "score": None if like[k] is None else round(like[k], 3),
                                           "dist_m": round(near, 2) if np.isfinite(near) else None,
                                           "at_counter": None if counter is None else round(counter, 2)})
                next_id += 1
        tracks = tracks.drop(columns=["_hx", "_hy"])
        # ayrılan parça aynı karede başka kamerada da görünüyorsa kameralar arası doğrulanmıştır
        new = tracks.global_id.isin([d["to"] for d in report["detached"]])
        spread = tracks.groupby(["frame", "global_id"]).camera.transform("nunique")
        tracks.loc[new, "status"] = np.where(spread[new] > 1, "confirmed", "single")
    tracks.to_csv(run / "tracks.csv", index=False)
    info["staff_refine"] = report
    (run / "run.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return report
