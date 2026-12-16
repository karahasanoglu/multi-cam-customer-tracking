"""Kesit bittikten sonra ortak kimliklerin düzeltilmesi (çevrimdışı geçiş).

Canlı çıktı her kareyi birkaç kare gecikmeyle yazar; o sürede olmayan birleşme ya da düzeltme geçmişe yansımaz ve aynı
kişi videoda kimlik değiştirir. Kayıtlı video işlenirken bütün kesit bilindiğinden, her kutunun bağlandığı andaki ham
kimliğine sırasıyla şunlar uygulanır:

1. Sıra düzeltmeleri (WorldTracker.relabels): kuyruktan çıkan kişilerin kimlikleri, kuyruktan çıktıkları andan beri.
2. Birleşmeler (WorldTracker.merges): birleşen kimlik kesitin başından itibaren hayatta kalanla gösterilir.
3. Yerel iz sürekliliği: bir kameranın yerel izi (yerel ID değişmeden) A, B, A kimlikleriyle görünüyorsa aradaki B
   dilimi A'dır. Bunun tipik nedeni önünden geçen birinin kutuyu bozması: dünya takipçisi görüşü A'dan koparır, o
   arada başka bir ize (B) bağlar ve bağ ancak çelişki birikince çözülür. Dilim en fazla MAX_FILL_SEC sürmeli ve o
   karelerde A aynı kamerada başka bir yerel izde görünmemeli (görünüyorsa yerel iz gerçekten başkasına geçmiştir).
   Sıra düzeltmesiyle değişmiş kutular doldurulmaz.
"""
import pandas as pd

MAX_FILL_SEC = 30.0


def alias_map(merges):
    """{düşen kimlik: hayatta kalan}"""
    return {int(m["dropped"]): int(m["kept"]) for m in merges}


def resolve(alias, gid):
    while gid in alias:
        gid = alias[gid]
    return gid


def apply_relabels(rows, relabels):
    """Sıra düzeltmeleri, canlı çıktıyla aynı kuralla: (kamera, yerel ID, güncel kimlik) eşleşen ve since <= kare < frame
    olan kutular; zincirli düzeltmeler sırasıyla uygulanır."""
    gid = rows.gid.copy()
    for r in relabels:
        hit = ((rows.camera == r["camera"]) & (rows.local_id == r["local_id"]) & (gid == r["old"])
               & (rows.frame >= r["since"]) & (rows.frame < r["frame"]))
        gid[hit] = r["new"]
    return gid


def _runs(values):
    """Ardışık eşit değerlerin [başlangıç, bitiş) aralıkları."""
    starts = [0] + [i for i in range(1, len(values)) if values[i] != values[i - 1]]
    return list(zip(starts, starts[1:] + [len(values)]))


def fill_sandwiches(rows, gid, max_frames, fixed=None):
    """Kural 3. fixed: sıra düzeltmesiyle değişmiş kutular (doldurulmaz). Dönüş: (yeni kimlikler, doldurmalar)."""
    gid = gid.copy()
    fixed = pd.Series(False, index=rows.index) if fixed is None else fixed
    by_camera_frame = rows.groupby(["camera", "frame"]).groups
    filled = []
    for (cam, local), index in rows.groupby(["camera", "local_id"]).groups.items():
        order = rows.loc[index].sort_values("frame").index
        frames = rows.frame[order].to_numpy()
        changed = True
        while changed:
            changed = False
            values = gid[order].to_numpy()
            runs = _runs(values)
            for k in range(1, len(runs) - 1):
                (s0, _), (s, e), (s2, _) = runs[k - 1], runs[k], runs[k + 1]
                a, b = values[s0], values[s]
                if values[s2] != a or frames[e - 1] - frames[s] + 1 > max_frames or fixed[order[s:e]].any():
                    continue
                others = [i for f in frames[s:e] for i in by_camera_frame[(cam, f)] if rows.local_id[i] != local]
                if (gid[others] == a).any():
                    continue
                gid[order[s:e]] = a
                filled.append(dict(camera=int(cam), local_id=int(local), first_frame=int(frames[s]),
                                   last_frame=int(frames[e - 1]), old=int(b), new=int(a)))
                changed = True
                break
    return gid, filled


def correct(rows, merges, relabels, fps, max_fill_sec=MAX_FILL_SEC):
    """rows: DataFrame (frame, camera, local_id, gid = bağlandığı andaki ham kimlik). Dönüş: (düzeltilmiş kimlikler,
    rapor)."""
    alias = alias_map(merges)
    gid = apply_relabels(rows, relabels)
    fixed = gid != rows.gid
    gid = gid.map(lambda g: resolve(alias, int(g)))
    before_fill = gid.copy()
    gid, filled = fill_sandwiches(rows, gid, round(max_fill_sec * fps), fixed)
    report = dict(merges=len(merges), relabels=len(relabels), fills=filled,
                  filled_boxes=int((gid != before_fill).sum()))
    return gid.astype(int), report


def id_changes(rows, gid):
    """Yerel izler içindeki kimlik değişimi sayısı (karşılaştırma için)."""
    frame = pd.DataFrame({"camera": rows.camera, "local_id": rows.local_id, "frame": rows.frame, "gid": gid})
    frame = frame.sort_values(["camera", "local_id", "frame"])
    same_track = (frame.camera == frame.camera.shift()) & (frame.local_id == frame.local_id.shift())
    return int((same_track & (frame.gid != frame.gid.shift())).sum())
