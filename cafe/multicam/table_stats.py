"""Çok kameralı bir çıktının (outputs/multicam/<ad>/tracks.csv) masa ve kuyruk istatistikleri.

Kişi, global ID'siyle sayılır; aynı karede bir kişi birden çok kamerada görünse de bir kez sayılır. Süreler kaynak
zamanıyla (time_sec sütunu) hesaplanır; her kare bir sonraki kareye kadar geçen süreyi temsil eder.

- Duruş: kişinin o karedeki duruşu, onu gören kameraların çoğunluğu (oturuyor / ayakta); eşitlikte kameralar arası
  üçgenlenen omuz yüksekliği karar verir (SIT_SHOULDER_MAX), o da yoksa masada oturan sayılır.
- Masada oturma: çoğunluğa göre oturan kişinin bir kamerada masaya atanmış olması (ortak masa `shared_table`, yoksa
  `local_table`; kameralar farklı masa derse çoğunluk); masanın yanında ayakta duran sayılmaz. Üç ve daha çok kamerada
  oturuşun bir anında en az iki kamera kişiyi oturur görüp aynı masaya atamış olmalı.
  Aynı masadaki iki oturuş arasında TABLE_EMPTY_SEC'ten kısa ara varsa tek oturuş sayılır; --min-oturma'dan kısa
  oturuşlar (masanın yanından geçen ya da bir an masaya atanan kişi) sayılmaz.
- Masa doluluğu: masada en az bir kişi varsa dolu; son kişi gittikten sonra TABLE_EMPTY_SEC daha dolu sayılır (videodaki
  dolu / boş etiketiyle aynı kural). Kesitin başına ya da sonuna değen dönemler eksik ölçülmüştür, ayrıca işaretlenir.
- Personel: tracks.csv'de status = staff olan kimlikler (mekânın personel kaydına uyanlar) hiçbir istatistiğe girmez.
- Kuyruk: çoğunluğa göre ayakta ve masaya atanmamış kişinin ayak noktasının kuyruk bölgesinde (çizilmişse) ya da
  kutusunun kasanın önünde (çizilmemişse) bulunduğu süre; kuyruk bölgesi birden çok kamerada çizilmişse yalnız tek
  kamerada görünen kimlikler sayılmaz (uzak kameranın aynı kişiye açtığı ikinci kutu);
  aradaki TABLE_EMPTY_SEC'ten kısa kopukluklar birleştirilir.

Çıktılar <ad>/stats/ altına: masalar.csv, oturuslar.csv, donemler.csv, kuyruk.csv, ozet.md ve durum.csv (kişi-kare
durumu: masa / kuyruk / diger; video ve aktivite bu kararı okur, cafe/multicam/activity.py). run_multicam her
çalışmanın sonunda kendisi üretir; elle:

    python -m cafe.multicam.table_stats --run outputs/multicam/D_k01_cam15_cam16
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from cafe import config


OTURUS_COLS = ["global_id", "masa", "baslangic_sn", "bitis_sn", "sure_sn", "kesik"]
DONEM_COLS = ["masa", "durum", "baslangic_sn", "bitis_sn", "sure_sn", "kesik"]
MASA_COLS = [
    "masa", "dolu_sn", "bos_sn", "dolu_orani", "dolu_donem", "bos_donem",
    "ort_dolu_sn", "ort_bos_sn", "ort_dolu_sn_kesiksiz", "ort_bos_sn_kesiksiz",
    "ort_kisi_dolu_iken", "en_cok_kisi", "farkli_kisi", "ort_oturma_sn",
]
KUYRUK_COLS = ["global_id", "baslangic_sn", "bitis_sn", "sure_sn", "kesik"]
SIT_SHOULDER_MAX = 1.18   # m; duruş eşitliğinde bundan alçak omuz oturuyor sayılır


def frame_durations(t):
    times = t.groupby("frame").time_sec.first().sort_index()
    gaps = times.shift(-1) - times
    return gaps.fillna(1 / config.FPS).clip(lower=0)


def session_runs(frames, durations, times, gap):
    """Ardışık karelerden oturumlar: [(başlangıç sn, bitiş sn, süre sn, kare kümesi)]."""
    out = []
    for f in sorted(frames):
        start, end = times[f], times[f] + durations[f]
        if out and start - out[-1][1] <= gap:
            out[-1][1] = end
            out[-1][2].add(f)
        else:
            out.append([start, end, {f}])
    return [(s, e, e - s, fs) for s, e, fs in out]


def sessions(frames, durations, times, gap):
    """Ardışık karelerden oturumlar: [(başlangıç sn, bitiş sn, süre sn)]; aradaki boşluk gap'ten kısaysa birleşir."""
    return [(s, e, d) for s, e, d, _ in session_runs(frames, durations, times, gap)]


def markdown(df):
    cells = [[("" if pd.isna(v) else str(v)) for v in row] for row in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(r) + " |" for r in cells])


def scene_tables(run):
    """Çıktının sahnesindeki ortak masa numaraları (tables.json): hiç kimsenin görünmediği masa da boş dönemle yazılır."""
    try:
        meta = json.loads((Path(run) / "run.json").read_text(encoding="utf-8"))
        data = json.loads(config.seq_config(meta["sequence"], "tables").read_text(encoding="utf-8"))
        return {int(v) for k, cam in data.items() if k.isdigit() for v in cam.values()}
    except (FileNotFoundError, OSError, ValueError, KeyError, AttributeError):
        return set()


def heights_of(run, t):
    """Çıktının kanıt dosyasından omuz yükseklikleri (yoksa None)."""
    try:
        from cafe.multicam.tracklet_ids import Evidence
        return shoulder_heights(t, Evidence.load_run(run).all_rows())
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None


def shoulder_heights(t, rows):
    """{(kare, global_id): omuz yüksekliği}: kameralar arası uyuşan gözlem çiftlerinden üçgenlenen omuz yüksekliğinin
    kişi-kare medyanı (kanıt satırları, tracklet_ids.ROW_COLS)."""
    import numpy as np
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[1] < 12:
        return pd.Series(dtype=float)
    ok = (rows[:, 5] > 0) & np.isfinite(rows[:, 11])
    r = rows[ok]
    sides = pd.DataFrame(np.vstack([r[:, [0, 1, 2, 11]], r[:, [0, 3, 4, 11]]]),
                         columns=["frame", "camera", "local_id", "height"]).astype({"frame": int, "camera": int,
                                                                                    "local_id": int})
    ids = t[["frame", "camera", "local_id", "global_id"]].astype(int).drop_duplicates(["frame", "camera", "local_id"])
    m = sides.merge(ids, on=["frame", "camera", "local_id"])
    return m.groupby(["frame", "global_id"]).height.median()


def seats(t, durations, times, start, end, min_sit, heights=None):
    """Kişi-kare masa oturuşları. (sit_votes sütunlu t, seat [frame, global_id, table, views], oturuş satırları, masa
    sütunu). heights: shoulder_heights() çıktısı; kameralar duruşta eşit kalırsa omuz yüksekliği karar verir."""
    gap = config.TABLE_EMPTY_SEC
    # Çok kameralı çıktıda ortak masa (shared_table) esastır; yoksa kamera-yerel masa (local_table) kullanılır.
    has_shared = "shared_table" in t.columns and t["shared_table"].notna().any()
    table_col = "shared_table" if has_shared else "local_table"

    # Kişinin o karedeki duruşu kameraların çoğunluğuyla (eşitlikte oturuyor): bir kameranın yanlış duruşu (ya da başka
    # birine verdiği kimlik) tek başına oturuş ya da bekleme yazmaz.
    vote = (t.posture == "Sitting").astype(int) - (t.posture == "Standing").astype(int)
    votes = vote.groupby([t.frame, t.global_id]).sum().rename_axis(["frame", "global_id"])
    # Eşitlikte (biri oturuyor, biri ayakta; tepeden bakan kamera bacakları görmez) üçgenlenen omuz yüksekliği karar
    # verir: oturan ~1.0 m, ayakta ~1.4 m (B_s04, E_s02, D_s01'de iki kameranın da aynı duruşu verdiği çiftler).
    if heights is not None and len(heights):
        h = heights.reindex(votes.index)
        tie = (votes == 0) & h.notna()
        votes = votes.where(~tie, (h < SIT_SHOULDER_MAX).map({True: 1, False: -1}))
    t = t.join(votes.rename("sit_votes"), on=["frame", "global_id"])
    # Kişi başına karede tek masa: çoğunluğa göre oturan kişi için atanmış ortak masaların çoğunluğu.
    seated = t[(t.sit_votes >= 0) & t[table_col].notna()]
    if seated.empty:
        seat = pd.DataFrame(columns=["frame", "global_id", "table", "views"])
    else:
        # Kameralar ayrışırsa kutu boyuyla ağırlıklı çoğunluk: kişiye yakın kamera (büyük kutu) masasını daha doğru görür;
        # uzaktaki kamera, kişinin arkasında kalan masayı yazabilir (A_s01: masa 2'de oturan kadın cam2/cam4'te masa 1'in
        # önüne düşüyor, cam1/cam3 masa 2 diyor; sayı eşitliğinde küçük numara kazanıyordu).
        vote = seated.assign(_w=(seated.y2 - seated.y1).clip(lower=1.0))
        vote = vote.groupby(["frame", "global_id", table_col])._w.sum().reset_index()
        vote = vote.sort_values(["frame", "global_id", "_w", table_col], ascending=[True, True, False, True])
        seat = (vote.drop_duplicates(["frame", "global_id"]).rename(columns={table_col: "table"})
                [["frame", "global_id", "table"]].astype({"table": int}).reset_index(drop=True))
        # Üç ve daha çok kamerada her masayı en az iki kamera görür: bir oturuş, bir anında iki kamera kişiyi oturur
        # görmüşse sayılır (yalnız bir kameranın oturur sandığı ayaktaki kişi ya da tek kameralık kopya kimlik sayılmaz).
        # Kamera, kişiyi oturur görüp aynı masaya atamışsa sayılır: başka bir masanın yanında oturan kişiyi tek kamera
        # en yakın masaya yazarsa (o masayı gören öbür kamera yazmazsa) oturuş sayılmaz.
        sitting = t[(t.sit_votes >= 0) & (t.posture == "Sitting") & t[table_col].notna()]
        sitting = sitting.merge(seat[["frame", "global_id", "table"]], on=["frame", "global_id"])
        sitting_views = (sitting[sitting[table_col].astype(int) == sitting.table]
                         .groupby(["frame", "global_id"]).camera.nunique())
        seat["views"] = sitting_views.reindex(pd.MultiIndex.from_frame(seat[["frame", "global_id"]]), fill_value=0).values
    confirm = t.camera.nunique() >= 3

    rows = []
    for (gid, table), g in list(seat.groupby(["global_id", "table"])):
        for s, e, d, fs in session_runs(g.frame, durations, times, gap):
            inside = g.frame.isin(fs).to_numpy()
            if d < min_sit or (confirm and (not inside.any() or g.views.values[inside].max() < 2)):
                kept = seat.index.isin(g.index[inside])
                seat = seat[~kept]
                continue
            rows.append(dict(global_id=int(gid), masa=int(table), baslangic_sn=round(s, 1), bitis_sn=round(e, 1),
                             sure_sn=round(d, 1), kesik=bool(s <= start + 1e-6 or e >= end - 1e-6),
                             _frames=(min(fs), max(fs))))
    return t, seat, rows, table_col


def state_table(t, times, seat_rows, queue_rows):
    """Kişi-kare durumu (frame, global_id, durum = masa / kuyruk / diger, masa); istatistiklerin saydığı oturuş ve
    bekleme dönemlerinin tam kare aralıkları (dönem içindeki kısa kopukluklar da)."""
    state = t[["frame", "global_id"]].drop_duplicates().set_index(["frame", "global_id"])
    state["durum"], state["masa"] = "diger", pd.NA
    frames = times.index.to_numpy()
    for kind, rows in (("kuyruk", queue_rows), ("masa", seat_rows)):  # masa öncelikli: sonra yazılır
        for r in rows:
            first, last = r["_frames"]
            span = frames[(frames >= first) & (frames <= last)]
            key = pd.MultiIndex.from_arrays([span, [r["global_id"]] * len(span)]).intersection(state.index)
            state.loc[key, "durum"] = kind
            state.loc[key, "masa"] = r["masa"] if kind == "masa" else pd.NA
    return state.reset_index().sort_values(["frame", "global_id"])


def write_states(out, t, times, seat_rows, queue_rows):
    """stats/durum.csv (state_table). Video ve aktivite bu tabloyu okur: videoda görünen durum istatistiğin saydığıyla
    aynıdır."""
    state = state_table(t, times, seat_rows, queue_rows)
    state.insert(1, "time_sec", state.frame.map(times).round(3))
    state.to_csv(out / "durum.csv", index=False)


def queue_cameras(run):
    """Kuyruk bölgesi çizilmiş kameralar (run.json'daki sekans ve kameralardan); bilinmiyorsa boş."""
    try:
        meta = json.loads((Path(run) / "run.json").read_text(encoding="utf-8"))
        return [c for c in meta["cameras"] if '"queue"' in config.zones_path(meta["sequence"], int(c)).read_text(encoding="utf-8")]
    except (OSError, KeyError, ValueError):
        return []


def queue_sessions(t, durations, times, start, end, min_wait, multi_camera_queue):
    """Kuyrukta bekleme dönemleri: (bölge türü, [dönem]). t: seats() çıktısı (sit_votes sütunlu)."""
    gap = config.TABLE_EMPTY_SEC
    # Oturan ya da herhangi bir kamerada masaya atanmış kişi kuyrukta sayılmaz (kişi-kare düzeyinde).
    # Görüntü kenarına değen kutunun masası sayılmaz: kesik kutuda ayaklar görünmez, kişi oturuyor ve yakındaki masada
    # sanılır (A_s01 cam4: masa 4'ün arkasında sırada bekleyen kişi alt kenarda yarım görünüyor).
    w, h = 1920, 1080  # Café kareleri
    cut = (t.x1 <= 2) | (t.y1 <= 2) | (t.x2 >= w - 2) | (t.y2 >= h - 2)
    any_table = t["local_table"].notna() & ~cut
    if "shared_table" in t.columns:
        any_table = any_table | (t["shared_table"].notna() & ~cut)
    on_table = any_table.groupby([t["frame"], t["global_id"]]).transform("any")
    queue = t[(t.sit_votes < 0) & (t.posture == "Standing") & (~on_table) & t.zone.notna() & (t.zone != "")]
    # Kuyruk bölgesini birden çok kamera görüyorsa yalnız tek kamerada görünen kimlik sayılmaz: gerçek bekleyen en az iki
    # kamerada görünür; tek kameralık kimlik uzak kameranın aynı kişiye açtığı ikinci kutudur (C_s01 cam10 karavan önü).
    if multi_camera_queue:
        seen_in = t.groupby("global_id").camera.nunique()
        queue = queue[queue.global_id.map(seen_in) > 1]
    kind = queue.zone.iloc[0] if len(queue) else "kuyruk"
    rows = []
    for gid, g in queue.groupby("global_id"):
        for s, e, d, fs in session_runs(g.frame.unique(), durations, times, gap):
            if d < min_wait:
                continue
            rows.append(dict(global_id=int(gid), baslangic_sn=round(s, 1), bitis_sn=round(e, 1), sure_sn=round(d, 1),
                             kesik=bool(s <= start + 1e-6 or e >= end - 1e-6), _frames=(min(fs), max(fs))))
    return kind, rows


def compute(run, min_sit=5.0, min_wait=3.0, name=None):
    """run/tracks.csv -> run/stats/; ozet.md yolunu döndürür. name: başlıktaki çıktı adı (varsayılan klasör adı)."""
    run = Path(run)
    out = run / "stats"
    out.mkdir(exist_ok=True)
    t = pd.read_csv(run / "tracks.csv").dropna(subset=["global_id"])
    t = t[t.status != "staff"]  # kayıtlı personel (cafe/multicam/staff.py) masa ve kuyrukta sayılmaz
    if t.empty:
        oturus = pd.DataFrame(columns=OTURUS_COLS)
        donemler = pd.DataFrame(columns=DONEM_COLS)
        masalar = pd.DataFrame(columns=MASA_COLS)
        kuyruk = pd.DataFrame(columns=KUYRUK_COLS)
        oturus.to_csv(out / "oturuslar.csv", index=False)
        donemler.to_csv(out / "donemler.csv", index=False)
        masalar.to_csv(out / "masalar.csv", index=False)
        kuyruk.to_csv(out / "kuyruk.csv", index=False)
        lines = [f"# {name or run.name}: masa ve kuyruk istatistikleri", "",
                 "Kesit süresi 0.0 sn. Kayıt yok.", "", "## Masalar", "", markdown(masalar), "",
                 "## Kişi başına oturma", "", markdown(oturus), "",
                 "## Bekleme (kuyruk bölgesi)", "", "Kayıt yok.", ""]
        (out / "ozet.md").write_text("\n".join(lines), encoding="utf-8")
        return out / "ozet.md"

    t = t.copy()
    t["global_id"] = t.global_id.astype(int)
    durations = frame_durations(t)
    times = t.groupby("frame").time_sec.first().sort_index()
    start, end = float(times.min()), float(times.max() + durations.iloc[-1])
    total_dur = max(end - start, 1e-9)
    gap = config.TABLE_EMPTY_SEC

    t, seat, rows, table_col = seats(t, durations, times, start, end, min_sit, heights_of(run, t))
    all_tables = sorted(set(seat.table.astype(int)) | set(t[table_col].dropna().astype(int))
                        | (scene_tables(run) if table_col == "shared_table" else set()))
    oturus = pd.DataFrame(rows, columns=OTURUS_COLS)
    oturus.to_csv(out / "oturuslar.csv", index=False)
    seat_rows = rows

    if len(seat):
        count = seat.groupby(["frame", "table"]).size().unstack(fill_value=0).reindex(times.index, fill_value=0)
    else:
        count = pd.DataFrame(index=times.index)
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
        table_periods = []
        for _, r in occupied.groupby(runs):
            s = float(times[r.index[0]])
            e = float(times[r.index[-1]] + durations[r.index[-1]])
            raw_dur = max(0.0, e - s)
            rec = dict(masa=int(table), durum="dolu" if r.iloc[0] else "boş", baslangic_sn=round(s, 1),
                       bitis_sn=round(e, 1), sure_sn=round(raw_dur, 1),
                       kesik=bool(s <= start + 1e-6 or e >= end - 1e-6), _raw_dur=raw_dur)
            table_periods.append(rec)
            periods.append({k: v for k, v in rec.items() if k != "_raw_dur"})
        p_t = pd.DataFrame(table_periods)
        full, empty = p_t[p_t.durum == "dolu"], p_t[p_t.durum == "boş"]
        present = n > 0
        weights = durations[present.index[present]]
        full_raw = float(full._raw_dur.sum()) if len(full) else 0.0
        empty_raw = float(empty._raw_dur.sum()) if len(empty) else 0.0
        summary.append(dict(
            masa=int(table),
            dolu_sn=round(full_raw, 1), bos_sn=round(empty_raw, 1),
            dolu_orani=round(min(1.0, max(0.0, full_raw / total_dur)), 3),
            dolu_donem=len(full), bos_donem=len(empty),
            ort_dolu_sn=round(float(full._raw_dur.mean()), 1) if len(full) else None,
            ort_bos_sn=round(float(empty._raw_dur.mean()), 1) if len(empty) else None,
            ort_dolu_sn_kesiksiz=round(float(full[~full.kesik]._raw_dur.mean()), 1) if (~full.kesik).any() else None,
            ort_bos_sn_kesiksiz=round(float(empty[~empty.kesik]._raw_dur.mean()), 1) if (~empty.kesik).any() else None,
            ort_kisi_dolu_iken=round(float((n[present] * weights).sum() / weights.sum()), 2)
            if present.any() and float(weights.sum()) > 0 else 0,
            en_cok_kisi=int(n.max()),
            farkli_kisi=int(oturus[oturus.masa == table].global_id.nunique()),
            ort_oturma_sn=round(float(oturus[oturus.masa == table].sure_sn.mean()), 1)
            if (oturus.masa == table).any() else None))
    pd.DataFrame(periods, columns=DONEM_COLS).to_csv(out / "donemler.csv", index=False)
    masalar = pd.DataFrame(summary, columns=MASA_COLS)
    masalar.to_csv(out / "masalar.csv", index=False)

    kind, rows = queue_sessions(t, durations, times, start, end, min_wait, len(queue_cameras(run)) > 1)
    kuyruk = pd.DataFrame(rows, columns=KUYRUK_COLS)
    kuyruk.to_csv(out / "kuyruk.csv", index=False)
    write_states(out, t, times, seat_rows, rows)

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
