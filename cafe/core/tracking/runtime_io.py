import csv
import json
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2

from cafe import config


@contextmanager
def open_source(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        try:
            if not cap.isOpened():
                raise ValueError(f"Video açılamadı: {args.video}")
            rate = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError(f"Geçersiz kaynak FPS: {rate}")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = min(rate, config.FPS)

            def frames():
                next_tick = 0
                source_frame = 0
                previous = -1.0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        if total > 0 and source_frame < total:
                            raise ValueError(f"Video okunamadı: {args.video}, kare {source_frame + 1}")
                        break
                    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if not math.isfinite(timestamp) or timestamp <= previous or timestamp < 0:
                        timestamp = max(source_frame / rate, previous + 1 / rate)
                    previous = timestamp
                    source_frame += 1
                    if rate <= config.FPS or timestamp + 1e-6 >= next_tick / fps:
                        next_tick = math.floor((timestamp + 1e-6) * fps) + 1
                        yield source_frame, timestamp, frame

            estimated = 1 + math.floor((total - 1) * fps / rate + 1e-9) if total else 0
            yield Path(args.video).stem, estimated, fps, frames()
        finally:
            cap.release()
    else:
        cam_dir = config.sequence_dir(args.seq) / f"cam{args.cam:02d}"
        paths = sorted((cam_dir / "frames").glob("*.jpg"))
        if not paths:
            raise ValueError(f"Kare bulunamadı: {cam_dir}")
        clip_map = config.sequence_dir(args.seq) / "clip_map.csv"
        if clip_map.is_file():
            with clip_map.open(encoding="utf-8") as f:
                paths = paths[:sum(1 for _ in csv.DictReader(f))]

        def frames():
            for i, path in enumerate(paths, 1):
                if path.stem != f"{i:06d}":
                    raise ValueError(f"Eksik veya sırasız kaynak karesi: {cam_dir}, beklenen {i}")
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Kare okunamadı: {path}")
                yield i, (i - 1) / config.FPS, image

        yield f"{args.seq}_cam{args.cam:02d}", len(paths), config.FPS, frames()


def open_csv(stack, folder, name, header):
    handle = stack.enter_context((folder / name).open("w", newline="", encoding="utf-8"))
    writer = csv.writer(handle)
    writer.writerow(header)
    return writer


def write_metadata(folder, details):
    (folder / "run.json").write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")


def staging_directory(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))


def publish(folder, target, status):
    suffix = folder.name.rsplit("-", 1)[-1]
    if status != "complete":
        return folder.rename(target.with_name(f"{target.name}_{status}_{suffix}"))
    previous = target.with_name(f"{target.name}_previous_{suffix}")
    if target.exists():
        target.rename(previous)
    try:
        return folder.rename(target)
    except OSError:
        if previous.exists() and not target.exists():
            previous.rename(target)
        raise
