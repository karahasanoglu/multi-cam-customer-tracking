"""Kalıcı global kimlik değişimleri: bir kişinin kimliği değişip eski kimliğe hiç dönmüyorsa.

Geçici değişimler önemsizdir: G3 -> G7 -> G3 gibi, kişi sonradan eski kimliklerinden birine dönüyorsa aradaki kimlik(ler)
atılır. Geriye kalan dizide ardışık iki farklı kimlik kalıcı bir değişimdir (G3 -> G19, sonra hiç G3 yok). İki yanı da
--min-sec saniyeden kısa sürmeyen değişimler ana listede; daha kısa olanlar (girişte ya da çıkışta bir-iki karelik
kimlik) yalnız sayılır.

- GT'si olan kesitlerde (xcam_gt.json) kutular her (kamera, kare) için GT kişileriyle eşlenir (IoU >= 0,5) ve değişim
  kişi başına, hem kamera kamera hem de bütün kameraların çoğunluk kimliğiyle aranır.
- GT'si olmayan kesitlerde kişi bilinmez; yerel izlerin (kamera, yerel id) içindeki kalıcı değişimler sınıflanır:
  "devir": eski kimlik aynı kamerada hemen başka bir yerel izde sürüyor (yerel takipçi başka kişiye geçti, kimlik kişiyi
  izledi; çoğunlukla doğru); "YENİ KİMLİK": eski kimlik o anda bütün kameralardan bitiyor ve izde o anda doğan yeni bir
  kimlik başlıyor (aynı kişi yeni kimlik aldı; asıl hata); "katılma": eski kimlik bitiyor, iz önceden var olan bir
  kimliğe geçiyor; "belirsiz": eski kimlik başka kameralarda sürüyor. Sahne kesmesindeki (run.json scene_cuts)
  değişimler tasarım gereğidir (kesmenin iki yanı bağlanmaz) ve ayrı sayılır.

Kimlikler varsayılan olarak kaydedilmiş kanıttan güncel kodla yeniden hesaplanır (cafe/tools/replay_ids.py gibi);
--as-is tracks.csv'deki kimlikleri olduğu gibi kullanır (videoda görünenler).

    python -m cafe.tools.id_changes outputs/multicam/D_s01_cam13_cam14_cam15_cam16 ... [--min-sec 1] [--as-is]
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
from cafe import config
from cafe.multicam import tracklet_ids as ti
from cafe.tools.eval_xcam import iou_matrix, load_gt, seq_of


def permanent_changes(timeline, min_frames):
    """timeline: kareye göre sıralı [(kare, saniye, kimlik)]. Dönüş: ([kalıcı değişim], kısa değişim sayısı); değişim =
    dict(önceki, sonraki, saniye, kare, önceki_sn, sonraki_sn)."""
    runs = []
    for f, t, g in timeline:
        if runs and runs[-1]["g"] == g:
            runs[-1].update(last=f, end=t, n=runs[-1]["n"] + 1)
        else:
            runs.append(dict(g=g, first=f, last=f, start=t, end=t, n=1))
    seen_before, keep = set(), []
    after = [set(r["g"] for r in runs[i + 1:]) for i in range(len(runs))]
    for i, r in enumerate(runs):
        # Önce görülmüş başka bir kimliğe sonradan dönülüyorsa bu dilim geçicidir.
        if (seen_before - {r["g"]}) & after[i]:
            seen_before.add(r["g"])
            continue
        seen_before.add(r["g"])
        if keep and keep[-1]["g"] == r["g"]:
            keep[-1].update(last=r["last"], end=r["end"], n=keep[-1]["n"] + r["n"])
        else:
            keep.append(dict(r))
    out, short = [], 0
    for a, b in zip(keep, keep[1:]):
        event = dict(old=int(a["g"]), new=int(b["g"]), sec=round(float(b["start"]), 1), frame=int(b["first"]),
                     old_sec=round(float(a["end"] - a["start"]), 1), new_sec=round(float(b["end"] - b["start"]), 1))
        if a["n"] < min_frames or b["n"] < min_frames:
            short += 1
        else:
            out.append(event)
    return out, short


def person_boxes(rows, gt):
    """Satır başına GT kişisi (IoU >= 0,5, kare başına Macar eşleme) ya da None."""
    person = np.full(len(rows), None, dtype=object)
    for (cam, frame), idx in rows.groupby(["camera", "frame"]).groups.items():
        G = [(p, b) for p, b in gt.get((int(cam), int(frame)), []) if p]
        if not G:
            continue
        idx = list(idx)
        M = iou_matrix([b for _, b in G], rows.loc[idx, ["x1", "y1", "x2", "y2"]].to_numpy())
        for a, k in zip(*linear_sum_assignment(-M)):
            if M[a, k] >= .5:
                person[rows.index.get_loc(idx[k])] = G[a][0]
    return person


def classify(rows, e, cam, local, window):
    """GT'siz kalıcı değişimin türü (modül belgesine bkz.)."""
    f, old, new = e["frame"], e["old"], e["new"]
    near = rows[(rows.frame >= f - 2) & (rows.frame <= f + window)]
    if ((near.camera == cam) & (near.local_id != local) & (near.g == old)).any():
        return "devir"
    if (rows[rows.frame > f + window].g == old).any():
        return "belirsiz"
    born = rows[rows.g == new].frame.min()
    return "YENİ KİMLİK" if born >= f - 2 else "katılma"


def analyse(run, as_is, min_sec, use_gt=True):
    run = Path(run)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(run / "tracks.csv")
    if as_is:
        gid = rows.global_id.fillna(ti.NO_ID).astype(int).to_numpy()
    else:
        gid, _ = ti.assign(rows, ti.Evidence.load_run(run), ti.LLR_MODEL, meta.get("relabels", []),
                           meta.get("scene_cuts", []))
    rows = rows.assign(g=gid)[gid != ti.NO_ID].reset_index(drop=True)
    diffs = np.diff(np.unique(rows.time_sec))
    fps = 1 / max(float(np.median(diffs)), 1e-6) if len(diffs) else config.FPS
    min_frames = max(1, round(min_sec * fps))
    seq = seq_of(run)
    gt_path = ROOT / f"data/cafe_rt/sequences/{seq}/xcam_gt.json"
    out = dict(seq=seq, gt=gt_path.is_file() and use_gt, events=[], short=0)
    cuts = set(int(f) for f in meta.get("scene_cuts", []))
    if out["gt"]:
        gt, _ = load_gt(ROOT, None, seq)
        rows["person"] = person_boxes(rows, gt)
        rows = rows[rows.person.notna()]
        for p, g in rows.groupby("person"):
            # Bütün kameralar: karede kişinin kutularının çoğunluk kimliği.
            per_frame = g.groupby("frame").agg(t=("time_sec", "first"), g=("g", lambda s: Counter(s).most_common(1)[0][0]))
            ev, short = permanent_changes(list(zip(per_frame.index, per_frame.t, per_frame.g)), min_frames)
            out["short"] += short
            cams = {}
            for cam, gc in g.groupby("camera"):
                gc = gc.sort_values("frame")
                cams[int(cam)] = permanent_changes(list(zip(gc.frame, gc.time_sec, gc.g)), min_frames)[0]
            for e in ev:
                e.update(person=p, cameras=sorted(c for c, es in cams.items()
                                                  if any(x["old"] == e["old"] and x["new"] == e["new"] for x in es)))
                out["events"].append(e)
            # Yalnız bir kamerada kalıcı olan değişimler (çoğunluk kimliği değişmeden)
            for c, es in cams.items():
                for e in es:
                    if not any(x["old"] == e["old"] and x["new"] == e["new"] for x in ev):
                        out["events"].append(dict(e, person=p, cameras=[c], single_camera=True))
    else:
        for (cam, local), g in rows.groupby(["camera", "local_id"]):
            g = g.sort_values("frame")
            ev, short = permanent_changes(list(zip(g.frame, g.time_sec, g.g)), min_frames)
            out["short"] += short
            for e in ev:
                kind = "sahne kesmesi" if e["frame"] in cuts else classify(rows, e, cam, local, min_frames)
                out["events"].append(dict(e, track=f"cam{int(cam)}:{int(local)}", kind=kind))
    out["events"].sort(key=lambda e: e["sec"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--min-sec", type=float, default=1.0, help="iki yanı da bundan uzun süren değişimler listelenir")
    p.add_argument("--as-is", action="store_true", help="tracks.csv'deki kimlikleri kullan (yeniden hesaplama)")
    p.add_argument("--no-gt", action="store_true", help="GT olsa da yerel iz bazında sınıfla (sınıflamayı sınamak için)")
    a = p.parse_args()
    for run in a.runs:
        r = analyse(run, a.as_is, a.min_sec, not a.no_gt)
        kind = "kişi bazında (GT)" if r["gt"] else "yerel iz bazında (GT yok)"
        counts = Counter(e["kind"] for e in r["events"] if "kind" in e)
        print(f"\n{run.name}: {len(r['events'])} kalıcı değişim, {kind}; {r['short']} kısa (< {a.min_sec:g} sn) sayılmadı"
              + (f"; {dict(counts)}" if counts else ""))
        for e in r["events"]:
            if e.get("kind") == "sahne kesmesi":
                continue
            who = e.get("person") or e.get("track")
            where = (f"kameralar {','.join(map(str, e['cameras']))}" if e.get("cameras") else "") + \
                    (" (yalnız bu kamerada)" if e.get("single_camera") else "")
            print(f"  {e['sec']:7.1f} sn (kare {e['frame']:4d})  {who:>10}  G{e['old']} -> G{e['new']}  "
                  f"önce {e['old_sec']} sn, sonra {e['new_sec']} sn  {where}{e.get('kind', '')}")


if __name__ == "__main__":
    main()
