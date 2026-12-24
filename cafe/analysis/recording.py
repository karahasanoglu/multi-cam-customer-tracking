"""Oturumu, ekranda gösterilen numaralarla hazır kesitlerle aynı biçimde kaydeder."""
import json
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd

from cafe import config
from cafe.core.multicam import table_stats
from cafe.core.results import build

ROOT = build.OUT / "sessions"
MIN_SEC = 10.0   # bundan kısa oturum kaydedilmez
TRACK_COLS = ["frame", "time_sec", "camera", "local_id", "global_id", "local_table", "shared_table", "status", "posture",
              "zone", "x1", "y1", "x2", "y2"]


def tracks_of(rows, shown, staff, last):
    """Gösterilen kutuların tracks.csv tablosu. rows: live.COLS satırları; shown: [(satır sırası, numara)]."""
    t = pd.DataFrame([(*rows[i][:4], g, *rows[i][5:]) for i, g in shown if g and rows[i][0] <= last],
                     columns=[c for c in TRACK_COLS if c != "status"])
    spread = t.groupby(["frame", "global_id"]).camera.transform("nunique")
    t.insert(7, "status", ["staff" if g in staff else "confirmed" if n > 1 else "single" for g, n in zip(t.global_id, spread)])
    return t


def staff_of(final, shown_staff):
    """Kayıttaki personel: takibin son listesi ve ekranda kutularının çoğu personel gösterilen numaralar. Numara sonradan
    başka numarayla birleşirse son listede yalnız yenisi durur, eski kutuların numarası da personel kalmalıdır.
    shown_staff: {numara: [müşteri kutusu, personel kutusu]}."""
    return {int(g) for g in final} | {int(g) for g, (guest, staff) in shown_staff.items() if staff > guest}


def save(session, last):
    """Oturumu kaydeder; dönüş: oturum adı, kaydedilecek kadar uzun değilse None."""
    if last < 1 or session.times[last - 1] < MIN_SEC:
        return None
    sid = time.strftime("%Y%m%d_%H%M%S", time.localtime(session.started)) + "_" + session.seq
    ROOT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".", dir=ROOT))
    try:
        run, out = work / "run", work / "out"
        run.mkdir()
        staff = staff_of(session.link.view.staff, session.composer.shown_staff)
        tracks_of(session.log.rows, session.composer.shown, staff, last).to_csv(run / "tracks.csv", index=False)
        with session.tracker.evidence_lock:
            session.tracker.evidence.save(run / "evidence.npz")
        (run / "run.json").write_text(json.dumps({
            "sequence": session.seq, "cameras": session.cams, "frames": last, "id_method": session.link.method,
            "staff": {str(g): {} for g in staff}}), encoding="utf-8")
        table_stats.compute(run, min_wait=config.QUEUE_MIN_SEC, name=sid)
        pd.DataFrame([r for r in session.composer.table_rows if r[0] <= last], columns=["frame", "table", "activity", "prob"]
                     ).to_csv(run / "activity.csv", index=False)
        info = {"id": sid, "kind": "live", "started": session.started, "ended": time.time(),
                "complete": last >= len(session.times)}
        build.build(run, out, video=session.video_path, extra=info)
        out.rename(ROOT / sid)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return sid
