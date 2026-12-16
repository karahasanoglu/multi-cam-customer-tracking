"""Mekân başına personel kaydı: personel görünüşüyle bir kez kaydedilir, her koşuda görünüşü uyan kimlik personel sayılır.

Kayıt: scenes/<mekân>/staff.json. Her personel için kamera başına bir görünüş vektörü (ReID, birim uzunluk) tutulur;
aynı kişi başka koşulardan da eklenebilir (örnek listesi büyür). Bir koşudaki her ortak kimliğin kamera başına
ortalama görünüşü çıkarılır (yalnız temiz, örtüşmesiz kırpıntılar: kanıttaki `clean`) ve kayıtla aynı kameradaki
vektöre kosinüsle karşılaştırılır; kameralar arası medyan skor eşiği geçen ve kayıttaki diğer personelden çok
müşterilere benzemeyen kimlik personeldir. Aynı kamera açısının görünüşü karşılaştırıldığı için kamera açısı
değişen dönemlerde personel yeniden kaydedilmelidir.

Kayıt ve eşik denetimi: python -m cafe.tools.staff_tool"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from cafe import config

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
