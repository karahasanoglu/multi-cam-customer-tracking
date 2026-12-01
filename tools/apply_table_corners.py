"""Masa köşe dosyasını (tools/table_tool.py) kameraların zones.json dosyalarına yazar.

Her kamerada masa bölgeleri köşe dosyasındakilerle değiştirilir ve masa numarası ortak numara olur; diğer bölgeler
(kasa, personel, sıra, ayna) olduğu gibi kalır. configs/<mekân>/<seq>/tables.json her kamerada birebir eşlemeye çevrilir, böylece
aynı masa her kamerada aynı numarayla çizilir ve eşleştirmede aynı masa sayılır.

    python tools/apply_table_corners.py --seq E_k01
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from zones import validate


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seq", required=True)
    a = p.parse_args()
    corners = json.loads((config.seq_config(a.seq, "table_corners")).read_text(encoding="utf-8"))
    mapping = {"note": f"Kamera başına masa numarası -> ortak masa numarası. Masalar table_corners.json "
                       "dosyasından çizildiği için numaralar her kamerada ortaktır."}
    for cam in corners["cameras"]:
        path = config.DATA_DIR / a.seq / f"cam{cam:02d}" / "zones.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"frame": 0, "done": True, "zones": []}
        tables = [{"type": "table", "id": int(gid), "points": [[round(x), round(y)] for x, y in views[str(cam)]["corners"]]}
                  for gid, views in sorted(corners["tables"].items(), key=lambda kv: int(kv[0]))
                  if len(views.get(str(cam), {}).get("corners", [])) == 4]
        data["zones"] = tables + [z for z in data["zones"] if z["type"] != "table"]
        validate(data, legacy=True)
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        mapping[str(cam)] = {str(t["id"]): t["id"] for t in tables}
        print(f"cam{cam}: masalar {[t['id'] for t in tables]}")
    (config.seq_config(a.seq, "tables")).write_text(json.dumps(mapping, indent=1, ensure_ascii=False),
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
