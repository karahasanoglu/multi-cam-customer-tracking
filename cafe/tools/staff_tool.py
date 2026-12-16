"""Personel kaydı (scenes/<mekân>/staff.json): bir koşunun kimliklerinden personeli seçme, eşiği sınama, uygulama.

    python -m cafe.tools.staff_tool pick  --run outputs/multicam/E_s02_...   # tarayıcıda: kimliğe tıkla, ad ver
    python -m cafe.tools.staff_tool check --run outputs/multicam/E_s01_...   # her kimliğin personel skoru
    python -m cafe.tools.staff_tool apply --run outputs/multicam/E_s01_...   # tracks.csv + istatistik (video değişmez)

Kayıttan sonraki her cafe.multicam.run koşusu personeli kendisi bulur: videoda "G<n> Personel" etiketi, tracks.csv'de
status = staff, masa / kuyruk istatistiklerinde sayılmaz. Personel aynı kamera açısındaki görünüşüyle eşleşir; kamera
açısı değişen dönemde yeniden kaydedin."""
import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import pandas as pd

from cafe import config
from cafe.multicam import staff, table_stats

PAGE = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>Personel kaydı</title>
<style>
body{font:14px system-ui,sans-serif;background:#16181d;color:#e6e6e6;margin:0;padding:14px 18px}
h1{font-size:17px;margin:0 0 4px} p{margin:4px 0 12px;color:#aab}
.row{display:flex;align-items:center;gap:10px;padding:6px;border:2px solid transparent;border-radius:8px;cursor:pointer}
.row:hover{border-color:#556} .row.staff{border-color:#d24ad2;background:#2a1d2c}
.id{width:150px;font-weight:600} .id small{display:block;font-weight:400;color:#aab}
.row img{height:120px;border-radius:4px;background:#000} .empty{width:60px;height:120px;background:#000;border-radius:4px}
#msg{position:fixed;right:18px;top:12px;background:#2d6a3e;padding:6px 10px;border-radius:6px;display:none}
</style>
<h1>Personel kaydı: <span id="run"></span></h1>
<p>Personel olan kimliğin satırına tıklayın ve ad verin; görünüşü mekânın personel kaydına eklenir. Mor çerçeve:
kayıttaki personele uyan kimlik (skor eşiği geçiyor). Mor satıra tıklamak o personelin kaydına bu koşudan
yeni örnek ekler.</p>
<div id="list"></div><div id="msg"></div>
<script>
async function load(){
  const s=await (await fetch('/api/state')).json();
  document.getElementById('run').textContent=s.run+'  (mekân '+s.venue+', eşik '+s.threshold+')';
  const list=document.getElementById('list'); list.innerHTML='';
  for(const g of s.ids){
    const row=document.createElement('div'); row.className='row'+(g.staff?' staff':'');
    const best=g.best?`${g.best[0]} ${g.best[1].toFixed(3)}`:'kayıt yok';
    row.innerHTML=`<div class="id">G${g.gid}<small>${g.seconds} sn · ${best}</small>`+
      (g.staff?`<small>PERSONEL: ${g.staff}</small>`:'')+`</div>`+
      s.cams.map(c=>g.crops.includes(c)?`<img src="/crop?gid=${g.gid}&cam=${c}">`:'<div class="empty"></div>').join('');
    row.onclick=async()=>{
      const name=prompt(`G${g.gid} personel olarak kaydedilsin. Ad:`, g.staff||g.best_name||'personel');
      if(!name) return;
      const r=await fetch('/api/register',{method:'POST',body:JSON.stringify({gid:g.gid,name})});
      const m=document.getElementById('msg'); m.textContent=(await r.json()).message; m.style.display='block';
      setTimeout(()=>m.style.display='none',2500); load();
    };
    list.appendChild(row);
  }
}
load();
</script></html>"""


def load_run(run):
    run = Path(run)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    tracks = pd.read_csv(run / "tracks.csv")
    return meta, tracks, staff.run_prototypes(run)


def crop(meta, tracks, gid, cam):
    rows = tracks[(tracks.global_id == gid) & (tracks.camera == cam)]
    if rows.empty:
        return None
    rows = rows.assign(area=(rows.x2 - rows.x1) * (rows.y2 - rows.y1))
    mid = rows.iloc[len(rows) // 4: max(len(rows) // 4 + 1, 3 * len(rows) // 4)]
    r = mid.loc[mid.area.idxmax()]
    image = cv2.imread(str(config.DATA_DIR / meta["sequence"] / f"cam{cam:02d}" / "frames" / f"{int(r.frame):06d}.jpg"))
    if image is None:
        return None
    x1, y1, x2, y2 = (int(v) for v in (r.x1, r.y1, r.x2, r.y2))
    piece = image[max(0, y1):y2, max(0, x1):x2]
    return cv2.imencode(".jpg", cv2.resize(piece, (round(piece.shape[1] * 240 / max(piece.shape[0], 1)), 240)))[1]


def pick(args):
    run = Path(args.run)
    meta, tracks, protos = load_run(run)
    venue = staff.venue_of(meta["sequence"])
    cams = sorted(int(c) for c in meta["cameras"])
    lock = threading.Lock()
    seconds = tracks.dropna(subset=["global_id"]).groupby("global_id").time_sec.agg(lambda s: s.max() - s.min())

    def state():
        registry = staff.load_registry(venue)
        ranked = staff.scores(protos, registry)
        found = staff.detect(protos, registry)
        ids = []
        for gid in sorted(protos, key=lambda g: -seconds.get(g, 0)):
            best = ranked[gid][0] if ranked.get(gid) else None
            ids.append({"gid": int(gid), "seconds": round(float(seconds.get(gid, 0)), 1),
                        "crops": sorted(protos[gid]), "staff": found.get(gid, {}).get("name"),
                        "best": [best[0], best[1]] if best else None, "best_name": best[0] if best else None})
        return {"run": run.name, "venue": venue, "threshold": registry.get("threshold", staff.THRESHOLD),
                "cams": cams, "ids": ids}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, body, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self.send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self.send(json.dumps(state()).encode("utf-8"), "application/json")
            elif url.path == "/crop":
                q = parse_qs(url.query)
                data = crop(meta, tracks, int(q["gid"][0]), int(q["cam"][0]))
                self.send(data.tobytes(), "image/jpeg") if data is not None else self.send(b"", "text/plain", 404)
            else:
                self.send(b"", "text/plain", 404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/register":
                return self.send(b"", "text/plain", 404)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            gid, name = int(body["gid"]), str(body["name"]).strip()
            with lock:
                registry = staff.load_registry(venue)
                try:
                    staff.register(registry, name, protos[gid], f"{run.name} G{gid}")
                except (KeyError, ValueError) as exc:
                    return self.send(json.dumps({"message": str(exc)}).encode("utf-8"), "application/json", 400)
                path = staff.save_registry(registry)
            print(f"G{gid} -> {name} ({path})")
            self.send(json.dumps({"message": f"G{gid} '{name}' olarak kaydedildi"}).encode("utf-8"),
                      "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(url, flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    server.serve_forever()


def check(args):
    meta, tracks, protos = load_run(args.run)
    registry = staff.load_registry(staff.venue_of(meta["sequence"]))
    if not registry["people"]:
        raise SystemExit("Mekânın personel kaydı boş: önce pick ile kaydedin")
    found = staff.detect(protos, registry)
    print(f"eşik {registry.get('threshold', staff.THRESHOLD)}")
    for gid, ranked in sorted(staff.scores(protos, registry).items(), key=lambda kv: -kv[1][0][1]):
        name, s, n = ranked[0]
        print(f"G{gid:<4} {name:<16} skor {s:.3f}  ({n} kamera)" + ("  PERSONEL" if gid in found else ""))


def apply(args):
    """Kayıtlı personeli var olan bir koşuya uygular: tracks.csv status = staff ve istatistikler (video değişmez)."""
    run = Path(args.run)
    meta, tracks, protos = load_run(run)
    found = staff.detect(protos, staff.load_registry(staff.venue_of(meta["sequence"])))
    mark = tracks.global_id.isin(list(found))
    tracks.loc[mark, "status"] = "staff"
    unmark = ~mark & (tracks.status == "staff")
    spread = tracks.groupby(["frame", "global_id"]).camera.transform("nunique")
    tracks.loc[unmark, "status"] = spread[unmark].gt(1).map({True: "confirmed", False: "single"})
    tracks.to_csv(run / "tracks.csv", index=False)
    meta["staff"] = {str(g): v for g, v in found.items()}
    (run / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("personel:", {f"G{g}": v["name"] for g, v in found.items()} or "yok")
    print(table_stats.compute(run))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("pick", "check", "apply"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True, type=Path)
        if name == "pick":
            s.add_argument("--port", type=int, default=8782)
            s.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    {"pick": pick, "check": check, "apply": apply}[a.command](a)


if __name__ == "__main__":
    main()
