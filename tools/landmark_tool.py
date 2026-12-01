"""Dört kamerada adlandırılmış landmark ve çizgi işaretleme aracı (dört kamera kalibrasyonu, adım 3).

Ekran: solda 2x2 ızgarada dört kameranın arka planı (ham piksel), ayrıca büyütme penceresi. Izgarada bir yere tıklamak
o bölgeyi büyütme penceresinde açar; asıl nokta büyütme penceresine tıklanarak konur (tam çözünürlük, 3x).

Öğe türleri (rehber: docs/landmark_rehberi.md)
  F  zemine değen nokta (z = 0)            T  masa üstü noktası (aynı gruptaki T'ler aynı yükseklikte)
  V  dikey çiftin bir ucu (aynı gruptaki V'ler aynı X, Y)   S  serbest 3B nokta (yükseklik bilinmiyor)
  L  zemin çizgisi (iki uç, z = 0)         D  dikey çizgi (iki uç)

Tuşlar
  f t v s l d   yeni öğenin türünü seç         n   seçili türde yeni öğe aç
  [ ]           grup numarası (T ve V için)    , .  önceki / sonraki öğe
  z             son tıklamayı geri al          x   seçili öğeyi sil (iki kez bas)
  b             arka plan / kare değiştir      - =  önceki / sonraki kare
  q / Esc       çık (her değişiklik anında kaydedilir)

Kalibrasyon dosyası (configs/<mekân>/<seq>/cameras.json, bundle_calib.py çıktısı) varsa çözülmüş landmark'ların izdüşümü
kırmızı artı ve hata (px) olarak çizilir."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from camera_model import load_cameras

CAMS = [13, 14, 15, 16]
POINT_TYPES, LINE_TYPES = "FTVS", "LD"
COLORS = {"F": (0, 220, 0), "T": (0, 200, 255), "V": (255, 120, 0), "S": (255, 0, 255), "L": (0, 255, 120),
          "D": (255, 200, 0)}
PANE = (960, 540)
ZOOM_SRC, ZOOM = 200, 3


def empty(seq, size):
    return {"sequence": seq, "image_size": list(size), "points": [], "lines": []}


def load(path, seq, size):
    if not path.exists():
        return empty(seq, size)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["sequence"] != seq or data["image_size"] != list(size):
        raise SystemExit(f"{path}: farklı sekans ya da çözünürlük")
    return data


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def items(data):
    return [("points", i) for i in range(len(data["points"]))] + [("lines", i) for i in range(len(data["lines"]))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="E_s01")
    p.add_argument("--out", type=Path, help="varsayılan configs/<mekân>/<seq>/landmarks.json")
    a = p.parse_args()
    out = a.out or config.seq_config(a.seq, "landmarks")
    backgrounds = {c: cv2.imread(str(config.OUT_DIR / "calibration" / f"{a.seq}_cam{c:02d}_bg.png")) for c in CAMS}
    if any(v is None for v in backgrounds.values()):
        raise SystemExit("Arka plan yok. Önce: python tools/calib_assist.py background --seq "
                         f"{a.seq} --cams 13 14 15 16")
    frames = {c: sorted((config.DATA_DIR / a.seq / f"cam{c:02d}" / "frames").glob("*.jpg")) for c in CAMS}
    size = backgrounds[CAMS[0]].shape[1::-1]
    data = load(out, a.seq, size)
    solution = {}
    solved_path = config.seq_config(a.seq, "cameras")
    if solved_path.exists():
        cameras = load_cameras(solved_path)
        landmarks = json.loads(solved_path.read_text(encoding="utf-8")).get("landmarks", {})
        solution = {name: {c: cam.project(np.float64(X))[0] for c, cam in cameras.items()} for name, X in landmarks.items()}

    state = dict(kind="F", group=1, current=None, zoom=None, pending=None, use_frame=False, frame=1, message="",
                 delete=False)
    history = []  # (section, index, cam) of each click, for undo
    if items(data):
        state["current"] = items(data)[-1]

    def image(c):
        if state["use_frame"] and frames[c]:
            return cv2.imread(str(frames[c][min(state["frame"], len(frames[c])) - 1]))
        return backgrounds[c]

    def item():
        if state["current"] is None:
            return None
        section, index = state["current"]
        return data[section][index]

    def new_item():
        kind = state["kind"]
        section = "points" if kind in POINT_TYPES else "lines"
        prefix = {"points": "P", "lines": "L"}[section]
        name = f"{prefix}{len(data[section]) + 1:02d}"
        entry = {"name": name, "type": kind, "obs": {}}
        if kind in "TV":
            entry["group"] = state["group"]
        data[section].append(entry)
        state["current"] = (section, len(data[section]) - 1)
        save(out, data)

    def place(cam, xy):
        it = item()
        if it is None:
            state["message"] = "Once 'n' ile yeni oge acin"
            return
        xy = [round(float(xy[0]), 1), round(float(xy[1]), 1)]
        key = str(cam)
        if it["type"] in LINE_TYPES:
            ends = it["obs"].setdefault(key, [])
            if len(ends) == 2:
                state["message"] = "Bu kamerada iki uc zaten var (z ile geri alin)"
                return
            ends.append(xy)
        else:
            it["obs"][key] = xy
        history.append((*state["current"], key))
        state["message"] = ""
        save(out, data)

    def undo():
        if not history:
            return
        section, index, key = history.pop()
        if index >= len(data[section]):
            return
        obs = data[section][index]["obs"]
        if section == "lines" and obs.get(key):
            obs[key].pop()
            if not obs[key]:
                obs.pop(key)
        else:
            obs.pop(key, None)
        state["current"] = (section, index)
        save(out, data)

    def grid_click(event, x, y, flags, extra):
        if event != cv2.EVENT_LBUTTONDOWN or y >= 2 * PANE[1]:
            return
        cam = CAMS[(y // PANE[1]) * 2 + x // PANE[0]]
        sx, sy = size[0] / PANE[0], size[1] / PANE[1]
        state["zoom"] = (cam, ((x % PANE[0]) * sx, (y % PANE[1]) * sy))

    def zoom_click(event, x, y, flags, extra):
        if event != cv2.EVENT_LBUTTONDOWN or state["zoom"] is None:
            return
        cam, (cx, cy) = state["zoom"]
        x0, y0 = int(round(cx - ZOOM_SRC / 2)), int(round(cy - ZOOM_SRC / 2))
        place(cam, (x0 + (x + .5) / ZOOM - .5, y0 + (y + .5) / ZOOM - .5))

    def draw(view, cam, scale, offset=(0, 0)):
        to = lambda q: (int(round((q[0] - offset[0] + .5) * scale - .5)), int(round((q[1] - offset[1] + .5) * scale - .5)))
        for section in ("points", "lines"):
            for idx, it in enumerate(data[section]):
                obs = it["obs"].get(str(cam))
                if not obs:
                    continue
                color = COLORS[it["type"]]
                thick = 3 if state["current"] == (section, idx) else 1
                if section == "points":
                    cv2.circle(view, to(obs), 5, color, thick)
                    label = it["name"] + (f"/{it['group']}" if "group" in it else "")
                    cv2.putText(view, label, to((obs[0] + 6 / scale, obs[1] - 6 / scale)), 0, .45, color, 1)
                    if it["name"] in solution and cam in solution[it["name"]]:
                        q = solution[it["name"]][cam]
                        cv2.drawMarker(view, to(q), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
                        err = np.hypot(q[0] - obs[0], q[1] - obs[1])
                        cv2.putText(view, f"{err:.0f}", to((q[0] + 6 / scale, q[1] + 14 / scale)), 0, .4, (0, 0, 255), 1)
                else:
                    for e in obs:
                        cv2.circle(view, to(e), 4, color, thick)
                    if len(obs) == 2:
                        cv2.line(view, to(obs[0]), to(obs[1]), color, thick)
                    cv2.putText(view, it["name"], to(obs[0]), 0, .45, color, 1)

    cv2.namedWindow("landmarks")
    cv2.namedWindow("zoom")
    cv2.setMouseCallback("landmarks", grid_click)
    cv2.setMouseCallback("zoom", zoom_click)
    print(__doc__)
    while True:
        panes = []
        for cam in CAMS:
            view = cv2.resize(image(cam), PANE)
            draw(view, cam, PANE[0] / size[0])
            cv2.putText(view, f"cam{cam}", (8, 24), 0, .7, (255, 255, 255), 2)
            panes.append(view)
        grid = np.vstack([np.hstack(panes[:2]), np.hstack(panes[2:])])
        it = item()
        seen = sorted(it["obs"]) if it else []
        lines = [f"yeni tur: {state['kind']}  grup: {state['group']}   oge: "
                 + (f"{it['name']} ({it['type']}{'/' + str(it.get('group')) if 'group' in it else ''}) kameralar {seen}"
                    if it else "-")
                 + f"   toplam nokta {len(data['points'])}, cizgi {len(data['lines'])}   "
                 + (f"kare {state['frame']}" if state["use_frame"] else "arka plan"),
                 "f t v s l d tur | n yeni | [ ] grup | , . oge | z geri | x sil | b kare/arka plan | - = kare | q cik",
                 state["message"] or "Izgarada bolge secin, noktayi zoom penceresine tiklayin."]
        bar = np.zeros((80, grid.shape[1], 3), np.uint8)
        for i, text in enumerate(lines):
            cv2.putText(bar, text, (8, 22 + 24 * i), 0, .55, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.imshow("landmarks", np.vstack([grid, bar]))
        if state["zoom"] is not None:
            cam, (cx, cy) = state["zoom"]
            x0, y0 = int(round(cx - ZOOM_SRC / 2)), int(round(cy - ZOOM_SRC / 2))
            src = cv2.copyMakeBorder(image(cam), ZOOM_SRC, ZOOM_SRC, ZOOM_SRC, ZOOM_SRC, cv2.BORDER_CONSTANT)
            patch = src[y0 + ZOOM_SRC:y0 + 2 * ZOOM_SRC, x0 + ZOOM_SRC:x0 + 2 * ZOOM_SRC]
            patch = cv2.resize(patch, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
            draw(patch, cam, ZOOM, (x0, y0))
            cv2.putText(patch, f"cam{cam}", (8, 24), 0, .7, (255, 255, 255), 2)
            cv2.imshow("zoom", patch)
        key = cv2.waitKey(30) & 255
        if key in (ord("q"), 27) or cv2.getWindowProperty("landmarks", cv2.WND_PROP_VISIBLE) < 1:
            break
        ch = chr(key) if key < 128 else ""
        if ch != "x":
            state["delete"] = False
        if ch and ch in "ftvsld":
            state["kind"] = ch.upper()
        elif ch == "n":
            new_item()
        elif ch in "[]":
            state["group"] = max(1, state["group"] + (1 if ch == "]" else -1))
        elif ch in ",." and items(data):
            order = items(data)
            pos = order.index(state["current"]) if state["current"] in order else 0
            state["current"] = order[(pos + (1 if ch == "." else -1)) % len(order)]
        elif ch == "z":
            undo()
        elif ch == "x" and it is not None:
            if state["delete"]:
                section, index = state["current"]
                data[section].pop(index)
                history.clear()
                state["current"] = items(data)[-1] if items(data) else None
                state["delete"], state["message"] = False, "Silindi"
                save(out, data)
            else:
                state["delete"], state["message"] = True, f"{it['name']} silinsin mi? Tekrar x"
        elif ch == "b":
            state["use_frame"] = not state["use_frame"]
        elif ch in "-=":
            state["frame"] = max(1, state["frame"] + (1 if ch == "=" else -1))
    cv2.destroyAllWindows()
    print(f"{len(data['points'])} nokta, {len(data['lines'])} cizgi -> {out}")


if __name__ == "__main__":
    main()
