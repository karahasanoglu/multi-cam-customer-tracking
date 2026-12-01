"""Bir sekansın masa köşelerini, kameraların yalnız döndüğü başka bir sekansa taşıyarak başlangıç dosyası yazar.

Taşıma configs/<mekân>/<hedef>/transfer.json homografisiyle yapılır (tools/transfer_seq.py ile aynı). Masalar günler arasında
yer değiştirebildiği için sonuç tools/table_tool.py ile kontrol edilip düzeltilmelidir. Var olan dosyanın üzerine
yazılmaz.

    python tools/seed_table_corners.py --seq E_k01 --source E_s01
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import config
from camera_model import load_cameras
from transfer_seq import mover


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seq", required=True)
    p.add_argument("--source", default="E_s01")
    a = p.parse_args()
    out = config.seq_config(a.seq, "table_corners")
    if out.exists():
        raise SystemExit(f"Zaten var: {out.relative_to(ROOT)}")
    source = json.loads((config.seq_config(a.source, "table_corners")).read_text(encoding="utf-8"))
    transfer = json.loads((config.seq_config(a.seq, "transfer")).read_text(encoding="utf-8"))
    if transfer["reference"] != a.source:
        raise SystemExit(f"Aktarım {transfer['reference']} sekansına göre, kaynak {a.source}")
    models = load_cameras(config.seq_config(a.source, "cameras"))
    cams = sorted(int(c) for c in transfer["cameras"])
    movers = {c: mover(np.asarray(transfer["cameras"][str(c)]["H"]), models[c].k, models[c].size) for c in cams}
    tables = {}
    for gid, views in source["tables"].items():
        for cam, view in views.items():
            c = int(cam)
            if c not in movers:
                continue
            w, h = models[c].size
            q = movers[c](view["corners"])
            tables.setdefault(gid, {})[cam] = {
                "frame": 0, "corners": [[round(float(np.clip(x, 0, w - 1)), 1), round(float(np.clip(y, 0, h - 1)), 1)]
                                        for x, y in q]}
    data = {"sequence": a.seq, "cameras": cams,
            "note": f"{a.source} köşelerinden kamera dönüşüyle taşındı; yeri değişen masalar elle düzeltilmeli.",
            "tables": tables}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
