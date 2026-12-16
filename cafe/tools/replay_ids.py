"""Ortak kimlikleri kaydedilmiş kanıttan yeniden belirler ve ölçer (GPU gerekmez, kesit başına saniyeler).

run_multicam'in çevrimdışı kipte yazdığı evidence.npz (veya eski evidence.pkl), tracks.csv ve run.json ile
src/tracklet_ids.assign yeniden çalıştırılır; tespit, yerel takip ve ReID yeniden yapılmaz. Böylece kimlik
adımındaki bir değişiklik ya da eşik bütün kesitlerde hemen denenir. Ölçülenler:
- GT'si olan kesitlerde (xcam_gt.json) kameralar arası IDF1, fazla kimlik, iki kişiyi karıştıran kimlik
  (cafe/tools/eval_xcam.py) ve kamera başına kimlik değişimlerinin nedenleri (cafe/tools/diag_idsw.py);
- her kesitte etiketsiz öz-tutarlılık metrikleri (cafe/multicam/qa.py).

    python -m cafe.tools.replay_ids outputs/multicam/D_s0*_cam13_cam14_cam15_cam16 outputs/multicam/D_r0*_cam13_cam14_cam15_cam16
    python -m cafe.tools.replay_ids <çıktılar> --set APPEARANCE_COS=.6 --set pair_llr.EM_ROUNDS=0
    python -m cafe.tools.replay_ids <çıktılar> --model logistic
    python -m cafe.tools.replay_ids <çıktılar> --save outputs/replay/taban.json
    python -m cafe.tools.replay_ids <çıktılar> --compare outputs/replay/taban.json

--set ADI=değer tracklet_ids ClusterConfig alanını (büyük/küçük harf duyarsız), pair_llr.ADI=değer LlrConfig alanını
küresel değişkenleri bozmadan bu çalıştırma için değiştirir; qa.ADI=değer qa eşiklerini ayarlar. --model: llr
(varsayılan, etiketsiz), logistic (cafe/multicam/pair_model.json) ya da özel JSON dosya yolu.
"""
import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from dataclasses import fields, replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from cafe.multicam import pair_llr
from cafe.multicam import qa
from cafe.multicam import tracklet_ids as ti
from cafe.multicam import world_tracking as wt
from cafe.tools.diag_idsw import events
from cafe.tools.eval_xcam import evaluate, load_gt, seq_of

_CLUSTER_FIELDS = {f.name for f in fields(ti.ClusterConfig) if f.name != "llr"}
_LLR_FIELDS = {f.name for f in fields(pair_llr.LlrConfig)}


def build_config(items):
    """--set listesini küresel mutasyon olmadan ClusterConfig'e uygular (qa/world_tracking eşikleri sınırlı izinli)."""
    cfg = ti.ClusterConfig.from_globals()
    llr = cfg.llr
    for item in items or ():
        if "=" not in item:
            sys.exit(f"Geçersiz --set biçimi (ADI=DEĞER beklenir): {item}")
        name, value = item.split("=", 1)
        val = ast.literal_eval(value)
        module, _, attr = name.rpartition(".")
        if module in ("", "tracklet_ids"):
            key = attr.lower()
            if key not in _CLUSTER_FIELDS:
                sys.exit(f"ClusterConfig içinde {attr} yok")
            cfg = replace(cfg, **{key: val})
        elif module == "pair_llr":
            key = attr.lower()
            if key not in _LLR_FIELDS:
                sys.exit(f"LlrConfig içinde {attr} yok")
            llr = replace(llr, **{key: val})
        elif module == "qa":
            if not hasattr(qa, attr):
                sys.exit(f"qa içinde {attr} yok")
            setattr(qa, attr, val)
        elif module == "world_tracking":
            if attr in wt.SETTINGS:
                wt.SETTINGS[attr] = val
            elif hasattr(wt, attr):
                setattr(wt, attr, val)
            else:
                sys.exit(f"world_tracking içinde {attr} yok")
        else:
            sys.exit(f"Desteklenmeyen --set modülü: {module}")
    return replace(cfg, llr=llr)


def replay(run, model, cfg=None):
    run = Path(run)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(run / "tracks.csv")
    ev = ti.Evidence.load_run(run)
    gid, report = ti.assign(rows, ev, model, meta.get("relabels", []), meta.get("scene_cuts", []), cfg=cfg)
    seq = meta.get("sequence") or seq_of(run)
    times = dict(zip(rows.frame.astype(int), rows.time_sec.astype(float)))
    out = dict(seq=seq, run=run.name, nodes=report["nodes"], qa=qa.compute(rows, gid, ev, times, meta.get("scene_cuts", [])))
    gt_path = ROOT / f"data/cafe_rt/sequences/{seq}/xcam_gt.json"
    if gt_path.is_file():
        gt, _ = load_gt(ROOT, None, seq)
        pred = defaultdict(list)
        for cam, frame, g, *box in zip(rows.camera, rows.frame, gid, rows.x1, rows.y1, rows.x2, rows.y2):
            if g != ti.NO_ID:
                pred[(int(cam), int(frame))].append((int(g), box))
        res = evaluate(gt, pred)
        out.update(idf1=res["idf1"], idtp=res["idtp"], n=res["n_gt"] + res["n_pred"],
                   extra=sum(len(v) - 1 for v in res["frag"].values()), mixed=len(res["mix"]))
        t = rows.assign(global_id=gid)[gid != ti.NO_ID]
        causes = Counter(e["cause"] for e in events(run, t))
        out.update(idsw=sum(causes.values()), causes=dict(causes))
    return out


def fmt(v, d=None):
    if v is None:
        return "-"
    if d is None:
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    diff = v - d
    if isinstance(v, float):
        return f"{v:.3f}" + (f"({diff:+.3f})" if abs(diff) >= 5e-4 else "")
    return f"{v}" + (f"({diff:+d})" if diff else "")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--set", action="append", metavar="ADI=DEĞER")
    p.add_argument("--model", default="llr",
                   help="eşleşme modeli: llr (varsayılan, etiketsiz), logistic (cafe/multicam/pair_model.json) ya da dosya yolu")
    p.add_argument("--save", type=Path, help="sonuçları JSON olarak yaz")
    p.add_argument("--compare", type=Path, help="önceki --save çıktısıyla farkları göster")
    p.add_argument("--causes", action="store_true", help="kimlik değişimi nedenlerini kesit başına yaz")
    a = p.parse_args()
    cfg = build_config(a.set)
    model = ti.load_model(a.model)
    if model is None:
        sys.exit(f"Model dosyası bulunamadı: {a.model}")
    before = {r["run"]: r for r in json.loads(a.compare.read_text(encoding="utf-8"))["runs"]} if a.compare else {}
    runs = [run for run in a.runs if ti.Evidence.evidence_path(run) is not None]
    if not runs:
        sys.exit("Kanıt dosyası (evidence.npz / evidence.pkl) içeren çıktı bulunamadı")
    results = [replay(run, model, cfg) for run in runs]

    cols = ["idf1", "extra", "mixed", "idsw", "nodes", *qa.SUMMARY]
    head = ["run"] + cols
    table = []
    for r in results:
        b = before.get(r["run"], {})
        vals = {**r["qa"], **{k: r.get(k) for k in ("idf1", "extra", "mixed", "idsw", "nodes")}}
        bv = {**b.get("qa", {}), **{k: b.get(k) for k in ("idf1", "extra", "mixed", "idsw", "nodes")}}
        table.append([r["seq"]] + [fmt(vals.get(c), bv.get(c) if bv.get(c) is not None and vals.get(c) is not None
                                       else None) for c in cols])
    total = {}
    gt = [r for r in results if "idf1" in r]
    if gt:
        total["idf1"] = 2 * sum(r["idtp"] for r in gt) / max(sum(r["n"] for r in gt), 1)
        for k in ("extra", "mixed", "idsw"):
            total[k] = sum(r[k] for r in gt)
    total["nodes"] = sum(r["nodes"] for r in results)
    for k in qa.SUMMARY:
        vals = [r["qa"][k] for r in results]
        total[k] = round(sum(vals) / len(vals), 4) if isinstance(vals[0], float) else sum(vals)
    bt = json.loads(a.compare.read_text(encoding="utf-8")).get("total", {}) if a.compare else {}
    table.append(["TOPLAM"] + [fmt(total.get(c), bt.get(c) if bt.get(c) is not None and total.get(c) is not None
                                   else None) for c in cols])
    widths = [max(len(str(x)) for x in col) for col in zip(head, *table)]
    for line in [head] + table:
        print("  ".join(str(x).rjust(w) for x, w in zip(line, widths)))
    if a.causes:
        for r in gt:
            print(r["seq"], r["causes"])
        print("toplam:", dict(sum((Counter(r["causes"]) for r in gt), Counter())))
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(json.dumps(dict(settings=a.set or [], runs=results, total=total), indent=1, ensure_ascii=False,
                                     default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
