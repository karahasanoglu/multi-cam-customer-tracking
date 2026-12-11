"""Çok kameralı bir çıktının (outputs/multicam/<ad>/tracks.csv) masa ve kuyruk istatistikleri.

Kişi, global ID'siyle sayılır; aynı karede bir kişi birden çok kamerada görünse de bir kez sayılır. Süreler kaynak
zamanıyla (time_sec sütunu) hesaplanır; her kare bir sonraki kareye kadar geçen süreyi temsil eder.

- Duruş: kişinin o karedeki duruşu, onu gören kameraların çoğunluğu (oturuyor / ayakta); eşitlikte masada oturan sayılır.
- Masada oturma: çoğunluğa göre oturan kişinin bir kamerada masaya atanmış olması (local_table; kameralar farklı masa
  derse çoğunluk); masanın yanında ayakta duran sayılmaz. Üç ve daha çok kamerada oturuşun bir anında en az iki kamera
  kişiyi oturur görmüş olmalı.
  Aynı masadaki iki oturuş arasında TABLE_EMPTY_SEC'ten kısa ara varsa tek oturuş sayılır; --min-oturma'dan kısa
  oturuşlar (masanın yanından geçen ya da bir an masaya atanan kişi) sayılmaz.
- Masa doluluğu: masada en az bir kişi varsa dolu; son kişi gittikten sonra TABLE_EMPTY_SEC daha dolu sayılır (videodaki
  dolu / boş etiketiyle aynı kural). Kesitin başına ya da sonuna değen dönemler eksik ölçülmüştür, ayrıca işaretlenir.
- Kuyruk: çoğunluğa göre ayakta ve masaya atanmamış kişinin ayak noktasının kuyruk bölgesinde (çizilmişse) ya da
  kutusunun kasanın önünde (çizilmemişse) bulunduğu süre;
  aradaki TABLE_EMPTY_SEC'ten kısa kopukluklar birleştirilir.

Çıktılar <ad>/stats/ altına: masalar.csv, oturuslar.csv, donemler.csv, kuyruk.csv ve ozet.md. run_multicam her
çalışmanın sonunda kendisi üretir; elle:

    python cafe/multicam/table_stats.py --run outputs/multicam/E_k01_cam15_cam16
"""
import argparse
from pathlib import Path

import pandas as pd

from cafe import config


def frame_durations(t):
    times = t.groupby("frame").time_sec.first().sort_index()
    gaps = times.shift(-1) - times
    return gaps.fillna(1 / config.FPS).clip(lower=0)


def sessions(frames, durations, times, gap):
    """Ardışık karelerden oturumlar: [(başlangıç sn, bitiş sn, süre sn)]; aradaki boşluk gap'ten kısaysa birleşir."""
    out = []
    for f in sorted(frames):
        start, end = times[f], times[f] + durations[f]
        if out and start - out[-1][1] <= gap:
            out[-1][1] = end
        else:
            out.append([start, end])
    return [(s, e, e - s) for s, e in out]


def markdown(df):
    cells = [[("" if pd.isna(v) else str(v)) for v in row] for row in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(r) + " |" for r in cells])


def compute(run, min_sit=5.0, min_wait=3.0, name=None):
    """run/tracks.csv -> run/stats/; ozet.md yolunu döndürür. name: başlıktaki çıktı adı (varsayılan klasör adı)."""
    t = pd.read_csv(run / "tracks.csv").dropna(subset=["global_id"])
    t["global_id"] = t.global_id.astype(int)
    durations = frame_durations(t)
    times = t.groupby("frame").time_sec.first()
    start, end = times.min(), times.max() + durations.iloc[-1]
    gap = config.TABLE_EMPTY_SEC
    out = run / "stats"
    out.mkdir(exist_ok=True)

    # Kişinin o karedeki duruşu kameraların çoğunluğuyla (eşitlikte oturuyor): bir kameranın yanlış duruşu (ya da başka
    # birine verdiği kimlik) tek başına oturuş ya da bekleme yazmaz.
    votes = t.groupby(["frame", "global_id"]).posture.agg(lambda s: (s == "Sitting").sum() - (s == "Standing").sum())
    t = t.join(votes.rename("sit_votes"), on=["frame", "global_id"])
    # Kişi başına karede tek masa: kameraların çoğunluğu.
    seated = t[(t.sit_votes >= 0) & (t.posture == "Sitting") & t.local_table.notna()]
    seat = (seated.groupby(["frame", "global_id"]).local_table.agg(lambda s: s.mode().min()).astype(int)
            .rename("table").reset_index())
    # Üç ve daha çok kamerada her masayı en az iki kamera görür: bir oturuş, bir anında iki kamera kişiyi oturur görmüşse
    # sayılır (yalnız bir kameranın oturur sandığı ayaktaki kişi ya da tek kameralık kopya kimlik sayılmaz).
    confirm = t.camera.nunique() >= 3
    views = seated.groupby(["frame", "global_id"]).camera.nunique()
    seat["views"] = views.reindex(pd.MultiIndex.from_frame(seat[["frame", "global_id"]])).values
    tables = sorted(set(seat.table)) or []
    all_tables = sorted(set(tables) | set(t.local_table.dropna().astype(int)))

    rows = []
    for (gid, table), g in list(seat.groupby(["global_id", "table"])):
        for s, e, d in sessions(g.frame, durations, times, gap):
            inside = (times[g.frame].values >= s) & (times[g.frame].values < e)
            if d < min_sit or confirm and g.views.values[inside].max() < 2:
                kept = seat.index.isin(g.index[inside])
                seat = seat[~kept]
                continue
            rows.append(dict(global_id=gid, masa=table, baslangic_sn=round(s, 1), bitis_sn=round(e, 1),
                             sure_sn=round(d, 1), kesik=s <= start + 1e-6 or e >= end - 1e-6))
    oturus = pd.DataFrame(rows, columns=["global_id", "masa", "baslangic_sn", "bitis_sn", "sure_sn", "kesik"])
    oturus.to_csv(out / "oturuslar.csv", index=False)

    count = seat.groupby(["frame", "table"]).size().unstack(fill_value=0).reindex(times.index, fill_value=0)
    periods, summary = [], []
    for table in all_tables:
        n = count[table] if table in count else pd.Series(0, index=times.index)
        occupied, last = [], None
        for f in times.index:
            if n[f] > 0:
                last = times[f]
            occupied.append(last is not None and times[f] - last < gap)
        occupied = pd.Series(occupied, index=times.index)
        runs = (occupied != occupied.shift()).cumsum()
        for _, r in occupied.groupby(runs):
            s = times[r.index[0]]
            e = times[r.index[-1]] + durations[r.index[-1]]
            periods.append(dict(masa=table, durum="dolu" if r.iloc[0] else "boş", baslangic_sn=round(s, 1),
                                bitis_sn=round(e, 1), sure_sn=round(e - s, 1),
                                kesik=s <= start + 1e-6 or e >= end - 1e-6))
        p_t = pd.DataFrame([x for x in periods if x["masa"] == table])
        full, empty = p_t[p_t.durum == "dolu"], p_t[p_t.durum == "boş"]
        present = n > 0
        weights = durations[present.index[present]]
        summary.append(dict(
            masa=table,
            dolu_sn=round(full.sure_sn.sum(), 1), bos_sn=round(empty.sure_sn.sum(), 1),
            dolu_orani=round(full.sure_sn.sum() / (end - start), 3),
            dolu_donem=len(full), bos_donem=len(empty),
            ort_dolu_sn=round(full.sure_sn.mean(), 1) if len(full) else None,
            ort_bos_sn=round(empty.sure_sn.mean(), 1) if len(empty) else None,
            ort_dolu_sn_kesiksiz=round(full[~full.kesik].sure_sn.mean(), 1) if (~full.kesik).any() else None,
            ort_bos_sn_kesiksiz=round(empty[~empty.kesik].sure_sn.mean(), 1) if (~empty.kesik).any() else None,
            ort_kisi_dolu_iken=round(float((n[present] * weights).sum() / weights.sum()), 2) if present.any() else 0,
            en_cok_kisi=int(n.max()),
            farkli_kisi=int(oturus[oturus.masa == table].global_id.nunique()),
            ort_oturma_sn=round(oturus[oturus.masa == table].sure_sn.mean(), 1)
            if (oturus.masa == table).any() else None))
    pd.DataFrame(periods).to_csv(out / "donemler.csv", index=False)
    masalar = pd.DataFrame(summary)
    masalar.to_csv(out / "masalar.csv", index=False)

    # Oturan ya da masaya atanmış kişi kuyrukta sayılmaz.
    queue = t[(t.sit_votes < 0) & (t.posture == "Standing") & t.local_table.isna() & t.zone.notna()
              & (t.zone != "")]
    kind = queue.zone.iloc[0] if len(queue) else "kuyruk"
    rows = []
    for gid, g in queue.groupby("global_id"):
        for s, e, d in sessions(g.frame.unique(), durations, times, gap):
            if d < min_wait:
                continue
            rows.append(dict(global_id=gid, baslangic_sn=round(s, 1), bitis_sn=round(e, 1), sure_sn=round(d, 1),
                             kesik=s <= start + 1e-6 or e >= end - 1e-6))
    kuyruk = pd.DataFrame(rows, columns=["global_id", "baslangic_sn", "bitis_sn", "sure_sn", "kesik"])
    kuyruk.to_csv(out / "kuyruk.csv", index=False)

    lines = [f"# {name or run.name}: masa ve kuyruk istatistikleri", "",
             f"Kesit süresi {end - start:.1f} sn. Kesik = dönem kesitin başına ya da sonuna değiyor (gerçek süre daha "
             f"uzun olabilir).", "", "## Masalar", "", markdown(masalar), "",
             "## Kişi başına oturma", "", markdown(oturus), "",
             f"## Bekleme ({'kuyruk bölgesi' if kind == 'queue' else 'kasa önü; kuyruk bölgesi çizilmemiş'})", "",
             markdown(kuyruk) if len(kuyruk) else "Kayıt yok.", ""]
    if len(kuyruk):
        lines += [f"Ortalama bekleme {kuyruk.sure_sn.mean():.1f} sn, en uzun {kuyruk.sure_sn.max():.1f} sn, "
                  f"{kuyruk.global_id.nunique()} kişi.", ""]
    (out / "ozet.md").write_text("\n".join(lines), encoding="utf-8")
    return out / "ozet.md"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--min-oturma", type=float, default=5.0, help="saniye; daha kısa oturuşlar sayılmaz")
    p.add_argument("--min-bekleme", type=float, default=3.0,
                   help="saniye; sıra alanından geçip giden kişinin kısa kaydı bekleme sayılmaz")
    a = p.parse_args()
    print(compute(a.run, a.min_oturma, a.min_bekleme))
