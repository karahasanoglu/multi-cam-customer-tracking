"""Annotate paired ground points and tables or epipolar landmarks at source resolution."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config
import zones
from epipolar import calibrate_fundamental, fit_fundamental, fit_tabletop
from pair_calibration import calibrate, project


def draw_epipolar_line(image, line, color):
    a, b, c = line
    height, width = image.shape[:2]
    if max(abs(a), abs(b)) < 1e-12:
        return
    if abs(a) > abs(b):
        ends = [(-(b * y + c) / a, y) for y in (0, height - 1)]
    else:
        ends = [(x, -(a * x + c) / b) for x in (0, width - 1)]
    if np.max(np.abs(ends)) > 2**30:
        return
    start, end = (tuple(np.rint(point).astype(int)) for point in ends)
    visible, start, end = cv2.clipLine((0, 0, width, height), start, end)
    if visible:
        cv2.line(image, start, end, color, 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="E_s01")
    parser.add_argument("--cams", nargs=2, type=int, default=[15, 16])
    parser.add_argument("--mode", choices=("ground", "epipolar"), default="ground")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    epipolar_mode = args.mode == "epipolar"
    dirs = [config.DATA_DIR / args.seq / f"cam{c:02d}" for c in args.cams]
    files = [sorted((d / "frames").glob("*.jpg")) for d in dirs]
    if not files[0] or [p.name for p in files[0]] != [p.name for p in files[1]]:
        raise ValueError("Kalibrasyon için aynı numaralı kaynak kareleri gerekli")
    n = 0
    def read_images():
        images = [cv2.imread(str(paths[n])) for paths in files]
        if any(im is None for im in images):
            raise ValueError(f"Okunamayan kare: {files[0][n].name}")
        return images

    images = read_images()
    sizes = [list(im.shape[1::-1]) for im in images]
    tables = [zones.load(d / "zones.json", size).get("table", {}) if not epipolar_mode and (d / "zones.json").exists() else {}
              for d, size in zip(dirs, sizes)]
    third_mode = "tabletop" if epipolar_mode else "tables"
    pairs = {"fit": [], "check": [], third_mode: []}
    if args.output.exists():
        saved = json.loads(args.output.read_text(encoding="utf8"))
        if (saved["sequence"], saved["cameras"], saved["image_sizes"]) != (args.seq, args.cams, sizes):
            raise ValueError("Mevcut dosya farklı bir sekans, kamera veya çözünürlük kullanıyor")
        if ("tables" in saved) == epipolar_mode:
            raise ValueError("Choose an output file for the selected calibration mode")
        pairs.update(fit=saved["fit"], check=saved["check"])
        pairs[third_mode] = saved.get(third_mode, [])

    mode, pending, message = "fit", None, ""
    pane_height = min(480, *(s[1] for s in sizes))
    widths = [round(s[0] * pane_height / s[1]) for s in sizes]

    def click(event, x, y, flags, extra):
        nonlocal pending, message
        if event != cv2.EVENT_LBUTTONDOWN or y >= pane_height:
            return
        side = int(x >= widths[0])
        if side != int(pending is not None):
            message = "Once sol, sonra sag goruntuye tiklayin."
            return
        p = [int((x - (widths[0] if side else 0)) * sizes[side][0] / widths[side]),
             int(y * sizes[side][1] / pane_height)]
        value = p
        if mode == "tables":
            hits = [tid for tid, poly in tables[side].items() if zones.contains(poly, p)]
            if len(hits) != 1:
                message = "Tek bir masanin icine tiklayin."
                return
            value = hits[0]
        if side:
            pairs[mode].append([pending, value])
            pending = None
        else:
            pending = value
        message = ""

    title = "Epipolar landmark calibration" if epipolar_mode else "Camera pair calibration"
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    F, last_fit, fit_message = None, None, ""
    colors = {"fit": (0, 215, 255), "check": (60, 250, 90)}
    if epipolar_mode:
        colors["tabletop"] = (255, 180, 70)
    try:
        while True:
            panes = []
            H = None
            if epipolar_mode:
                if last_fit != pairs["fit"]:
                    last_fit = pairs["fit"].copy()
                    F, fit_message = None, ""
                    if len(last_fit) >= 8:
                        try:
                            F = fit_fundamental(last_fit, sizes)
                        except ValueError as exc:
                            fit_message = str(exc)
            elif len(pairs["fit"]) >= 4:
                coords = np.asarray(pairs["fit"], np.float32)
                H, _ = cv2.findHomography(coords[:, 1], coords[:, 0], method=0)
            for side, im in enumerate(images):
                view = im.copy()
                for tid, poly in tables[side].items():
                    pts = poly.astype(np.int32)
                    cv2.polylines(view, [pts], True, (230, 170, 40), 1)
                    cv2.putText(view, f"T{tid}", tuple(pts.mean(0).astype(int)), 0, .9, (230, 170, 40), 2)
                for key, color in colors.items():
                    for index, pair in enumerate(pairs[key], 1):
                        point = tuple(np.rint(pair[side]).astype(int))
                        cv2.circle(view, point, 6, color, 2)
                        cv2.putText(view, key[0] + str(index), point, 0, .8, color, 2)
                        if F is not None and (key == "check" or (key == "fit" and index == len(last_fit))):
                            transform = F if side else F.T
                            draw_epipolar_line(view, transform @ [*pair[1 - side], 1], color)
                        if side == 0 and H is not None:
                            try:
                                predicted = project(H, pair[1])
                            except ValueError:
                                continue
                            if np.all(np.abs(predicted) < 1e6):
                                predicted = tuple(predicted.round().astype(int))
                                cv2.drawMarker(view, predicted, (0, 0, 255))
                                cv2.line(view, point, predicted, (0, 0, 255), 2)
                if side == 0 and pending is not None and mode != "tables":
                    cv2.circle(view, tuple(pending), 9, (255, 255, 255), 2)
                if side == 1 and pending is not None and F is not None:
                    draw_epipolar_line(view, F @ [*pending, 1], (255, 255, 255))
                panes.append(cv2.resize(view, (widths[side], pane_height)))
            bar = np.zeros((83, sum(widths), 3), np.uint8)
            table_count = len(pairs[third_mode]) if epipolar_mode else pairs[third_mode]
            prompt = "Click right image" if pending is not None else "Click left image"
            if epipolar_mode and mode == "fit" and pending is None:
                prompt = "Click a shared landmark at a different height or depth (8+ fit, 2+ check)"
            if mode == "tabletop" and pending is None:
                prompt = "Click the top corner of a table. Spread at least four matches across tables."
            lines = [f"cam{args.cams[0]} / cam{args.cams[1]}   frame {n+1}   mode {mode}   "
                     f"fit {len(pairs['fit'])}  check {len(pairs['check'])}   {third_mode} {table_count}",
                     f"1 fit | 2 check | 3 {third_mode} | A/D previous/next | Z undo in mode | S save | Q exit",
                     message or (fit_message if mode == "fit" and pending is None else "") or prompt]
            for i, line in enumerate(lines):
                cv2.putText(bar, line, (8, 20 + i * 26), 0, .54, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.imshow(title, np.vstack((np.hstack(panes), bar)))
            key = cv2.waitKey(40) & 255
            if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (49, 50, 51):
                mode, pending = ("fit", "check", third_mode)[key - 49], None
                message = ""
            elif key in (ord("a"), ord("d")):
                n = min(max(0, n + (1 if key == ord("d") else -1)), len(files[0]) - 1)
                images, pending = read_images(), None
            elif key == ord("z"):
                if pending is None and pairs[mode]:
                    pairs[mode].pop()
                pending = None
                message = ""
            elif key == ord("s"):
                if pending is not None:
                    message = "Once cifti tamamlayin."
                    continue
                try:
                    if epipolar_mode:
                        _, errors = calibrate_fundamental(args.seq, args.cams, sizes, pairs["fit"], pairs["check"])
                        result = dict(sequence=args.seq, cameras=args.cams, image_sizes=sizes,
                                      fit=pairs["fit"], check=pairs["check"])
                        if pairs["tabletop"]:
                            fit_tabletop(pairs["tabletop"], sizes)
                            result["tabletop"] = pairs["tabletop"]
                        check_errors = errors.max(axis=1)
                    else:
                        result = calibrate(args.seq, args.cams, sizes, **pairs)
                        check_errors = result["check_errors_px"]
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    tmp = args.output.with_suffix(".tmp")
                    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
                    tmp.replace(args.output)
                    message = f"Saved. Check errors (px): {np.round(check_errors, 1)}"
                except ValueError as exc:
                    message = str(exc)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
