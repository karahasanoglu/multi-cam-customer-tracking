"""Kimlik ayarlarının bütün mekânlardaki etkisi: kaydedilmiş koşuların kanıtı üzerinde kimlik adımını yeniden çalıştırır.

Bir kural ya da ayar değiştirirken hiçbir mekânı bozmadığını göstermek için kullanılır (çıkarım yeniden yapılmaz).
  D_s01-03 (GT var): IDF1 / ID değişimi / fazla kimlik
  B, C, E (GT yok):  kimlik sayısı / kalıcı yerel iz değişimi / kameralar arası çelişki oranı
                     + GROUPS: aynı kişiye ait bilinen yerel izlerin tek kimlik alma oranı (1.00 = hepsi tek kimlik)

Kullanım (proje kökünden):
  python -m cafe.tools.eval_ids temel RETURN_COS=None TEMP_GAP=20,TEMP_K=1
Her argüman bir satır: 'temel' bugünkü ayarlar; 'AD=değer[,AD=değer]' tracklet_ids ayarlarının üstüne yazar.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from cafe import config
from cafe.multicam import qa, tracklet_ids as ti
from cafe.tools import replay_ids as rp

GT_RUNS = ["D_s01_cam13_cam14_cam15_cam16_eval", "D_s02_cam13_cam14_cam15_cam16_eval",
           "D_s03_cam13_cam14_cam15_cam16_eval"]
RUNS = ["B_s04_cam05_cam06_cam07_cam08_nh5_x35", "B_s05_cam05_cam06_cam07_cam08_nh2_x35",
        "E_s02_cam17_cam18_cam19_cam20_rot_x35_v4", "E_s03_cam17_cam18_cam19_cam20_rot_x35_v3",
        "C_s01_cam09_cam10_cam11_cam12_nh3_x35", "C_s02_cam09_cam10_cam11_cam12_nh2_x35"]
# Videoda doğrulanmış kişiler: (kamera, yerel iz) listesi; düzeltilen hataların geri gelmediğini izler.
GROUPS = {
    "B_s04_cam05_cam06_cam07_cam08_nh5_x35": {"sarı": [(5, 1), (6, 4), (8, 10)], "ceket": [(7, 7), (5, 7), (6, 16)]},
    "B_s05_cam05_cam06_cam07_cam08_nh2_x35": {"c8kadın": [(5, 10), (6, 2), (7, 9), (8, 1)],
                                              "bej": [(5, 7), (5, 14), (6, 6), (7, 12), (8, 7)]},
    "C_s01_cam09_cam10_cam11_cam12_nh3_x35": {"hırka": [(10, 18), (9, 17), (11, 17), (11, 15)]},
    "C_s02_cam09_cam10_cam11_cam12_nh2_x35": {"bluz": [(9, 4), (9, 18), (10, 8), (10, 16), (11, 8), (12, 6)],
                                              "barista": [(10, 2), (11, 1)]},
}


def changes(rows, gid):
    """Kalıcı yerel iz değişimi: bir yerel izin en az 5 karelik kesimleri arasında kimliğin değiştiği yer sayısı."""
    t = rows.assign(g=gid)
    t = t[t.g != ti.NO_ID].sort_values("frame")
    n = 0
    for _, x in t.groupby(["camera", "local_id"]):
        seg = x.groupby((x.g != x.g.shift()).cumsum()).agg(g=("g", "first"), n=("frame", "size"))
        seg = seg[seg.n >= 5]
        n += int((seg.g != seg.g.shift()).sum() - 1) if len(seg) else 0
    return n


def group_share(rows, gid, tracks):
    """Gruptaki yerel izlerin satırlarının en sık kimliği alan payı."""
    t = rows.assign(g=gid)
    x = t[pd.Series(list(zip(t.camera, t.local_id))).isin(tracks).values]
    return (x.g == x.g.mode().iloc[0]).mean() if len(x) else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("settings", nargs="+", help="'temel' ya da 'AD=değer[,AD=değer]'")
    args = p.parse_args()
    model = ti.load_model("llr")
    root = config.OUT_DIR / "multicam"
    cache = {}
    for v in args.settings:
        sets = [] if v == "temel" else v.split(",")
        cfg = rp.build_config(sets)
        out = []
        for r in GT_RUNS:
            res = rp.replay(root / r, model, cfg)
            out.append(f"{r[:5]} {res['idf1']:.3f}/{res['idsw']}/{res['extra']}")
        for r in RUNS:
            run = root / r
            if r not in cache:
                cache[r] = (json.loads((run / "run.json").read_text(encoding="utf-8")), pd.read_csv(run / "tracks.csv"),
                            ti.Evidence.load_run(run))
            meta, rows, ev = cache[r]
            gid, _ = ti.assign(rows, ev, model, meta.get("relabels", []), meta.get("scene_cuts", []), cfg=cfg)
            clock = dict(zip(rows.frame.astype(int), rows.time_sec.astype(float)))
            q = qa.compute(rows, gid, ev, clock, meta.get("scene_cuts", []))
            s = f"{r[:5]} {q['ids']}/{changes(rows, gid)}/{q['xcam_contradiction']:.2f}"
            s += "".join(f" {name}{group_share(rows, gid, tr):.2f}" for name, tr in GROUPS.get(r, {}).items())
            out.append(s)
        print(f"{v:26s} | " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
