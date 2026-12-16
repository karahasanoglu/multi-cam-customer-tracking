"""Bir sekansın kamera başına masa numaralarını referans sekansın ortak numaralarına eşler ve
scenes/<mekân>/<seq>/tables.json dosyasını yazar.

Masa bölgeleri her kamerada ayrı çizildiğinde numaralar kameradan kameraya farklı sırada olabilir; o zaman "oturan iki
görüntü aynı masada olmalı" kuralı aynı kişiyi reddeder. Kamera başına, bu sekanstaki masa çokgenlerinin merkezleri
referans sekanstaki (numaraları ortak olan) masa merkezleriyle en yakın eşleşmeyle (Macar yöntemi) eşlenir. Kameralar
aynı yerde durduğu için merkezler birkaç on piksel içinde örtüşür; bir eşleşme max_shift'ten uzaksa araç durur.

    python -m cafe.tools.match_tables --seq D_s02 --reference D_s01

--geometry: referans gerekmez; sekans kalibre edilmişse her kameradaki masa çokgenleri kamera modeliyle masa üstü
yüksekliğinde zemin planına izdüşürülür ve kameralar arasında konuma göre eşlenir (aynı masa D'de en çok 0,44 m ayrık,
komşu masalar en az 1,33 m). Ortak numara, kümedeki kameraların çoğunun verdiği numaradır (boşsa), yoksa ilk boş sayı.

    python -m cafe.tools.match_tables --seq D_s02 --geometry
"""
import argparse
import json
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from cafe import config
from cafe.tracking import zones
from cafe.multicam.camera_model import TABLE_MATCH_M, load_cameras, table_plan_centres
from cafe.tracking.zones import validate


def table_centres(seq, cam):
    path = config.zones_path(seq, cam)
    if not path.is_file():
        return {}
    data = validate(json.loads(path.read_text(encoding="utf-8")), legacy=True)
    return {z["id"]: np.mean(np.asarray(z["points"], float), axis=0) for z in data["zones"] if z["type"] == "table"}


def match(seq, reference, cams, max_shift):
    """{kamera: {bu sekanstaki masa: ortak masa}}; referans tables.json'daki ortak numaralar kullanılır."""
    shared = json.loads(config.seq_config(reference, "tables").read_text(encoding="utf-8"))
    mapping = {}
    for cam in cams:
        own, ref = table_centres(seq, cam), table_centres(reference, cam)
        if not own:
            continue
        a, b = sorted(own), sorted(ref)
        cost = np.array([[np.linalg.norm(own[i] - ref[j]) for j in b] for i in a])
        rows, cols = linear_sum_assignment(cost)
        mapping[cam] = {}
        for r, k in zip(rows, cols):
            if cost[r, k] > max_shift:
                raise SystemExit(f"cam{cam}: masa {a[r]} referans masa {b[k]} ile {cost[r, k]:.0f} px uzakta "
                                 f"(> {max_shift} px); bölgeleri kontrol edin.")
            mapping[cam][a[r]] = shared[str(cam)][str(b[k])]
            print(f"cam{cam}: masa {a[r]} -> ortak {mapping[cam][a[r]]} ({cost[r, k]:.0f} px)")
        missing = set(a) - set(mapping[cam])
        if missing:
            raise SystemExit(f"cam{cam}: referansta karşılığı olmayan masalar {sorted(missing)}")
    return mapping


def geometric(seq, cams, max_dist=TABLE_MATCH_M):
    """{kamera: {masa: ortak masa}}: masaların zemin planındaki konumlarından, referans sekans olmadan."""
    models = load_cameras(config.seq_config(seq, "cameras"))
    centres = {}
    for cam in cams:
        path = config.zones_path(seq, cam)
        if cam in models and path.is_file():
            centres[cam] = table_plan_centres(zones.load(path, models[cam].size).get("table", {}), models[cam])
    groups = []   # [{kamera: masa}, [merkezler]]
    for cam in sorted(centres, key=lambda c: -len(centres[c])):
        own = sorted(centres[cam])
        if groups and own:
            cost = np.array([[np.linalg.norm(centres[cam][t] - np.mean(g[1], axis=0)) for g in groups] for t in own])
            rows, cols = linear_sum_assignment(cost)
            matched = {own[r]: k for r, k in zip(rows, cols) if cost[r, k] <= max_dist}
        else:
            matched = {}
        for t in own:
            if t in matched:
                groups[matched[t]][0][cam] = t
                groups[matched[t]][1].append(centres[cam][t])
            else:
                groups.append([{cam: t}, [centres[cam][t]]])
    used, mapping = set(), {cam: {} for cam in centres}
    for views, _ in sorted(groups, key=lambda g: -len(g[0])):
        wanted = Counter(views.values()).most_common(1)[0][0]
        shared = wanted if wanted not in used else next(i for i in range(1, 1000) if i not in used)
        used.add(shared)
        for cam, t in views.items():
            mapping[cam][t] = shared
        print(f"ortak masa {shared}: " + ", ".join(f"cam{c} masa {t}" for c, t in sorted(views.items())))
    return mapping


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seq", required=True)
    p.add_argument("--reference", default="D_s01", help="ortak masa numaraları doğru olan sekans")
    p.add_argument("--geometry", action="store_true", help="referans yerine kalibrasyonla zemin konumundan eşle")
    p.add_argument("--cams", type=int, nargs="+", default=[13, 14, 15, 16])
    p.add_argument("--max-shift", type=float, default=200.0, help="izin verilen en büyük merkez farkı (px)")
    a = p.parse_args()
    if a.geometry:
        mapping = geometric(a.seq, a.cams)
        note = ("Kamera başına masa numarası -> ortak masa numarası; cafe/tools/match_tables.py --geometry ile masaların "
                "zemin planındaki konumlarından üretildi.")
    else:
        mapping = match(a.seq, a.reference, a.cams, a.max_shift)
        note = (f"Kamera başına masa numarası -> ortak masa numarası; cafe/tools/match_tables.py ile {a.reference} "
                "sekansının masalarına en yakın eşleşmeyle üretildi.")
    out = {"note": note}
    out.update({str(c): {str(k): int(v) for k, v in sorted(m.items())} for c, m in mapping.items()})
    path = config.seq_config(a.seq, "tables")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
