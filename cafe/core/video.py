"""Kesitlerin karelerini senkron okuma, zamanları ve dörtlü görüntü."""
import argparse
import csv
import queue
import subprocess
import threading
from itertools import zip_longest

import numpy as np

from cafe import config
from cafe.core.tracking.runtime_io import open_source


def frame_path(seq, cam, frame):
    return config.sequence_dir(seq) / f"cam{cam:02d}" / "frames" / f"{int(frame):06d}.jpg"


def align_frames(sources, cams=(1, 2), strict=True):
    """strict=False (separate video files): stop at the shortest source instead of failing."""
    for idx, pair in enumerate(zip_longest(*sources), 1):
        if not strict and any(item is None for item in pair):
            return
        for cam, item in zip(cams, pair):
            if item is None or item[0] != idx:
                raise ValueError(f"cam{cam:02d}: senkron kare eksik: {idx}")
        yield idx, [item[2] for item in pair]


def source_times(seq, source_fps=29.97):
    """Seconds of each sequence frame from clip_map.csv: frames of one clip are orig_frame apart in the source video,
    consecutive clips are taken as back to back."""
    path = config.sequence_dir(seq) / "clip_map.csv"
    if not path.is_file():
        return None
    times, previous = [], None
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if previous is None:
                times.append(0.0)
            elif row["clip"] == previous["clip"]:
                times.append(times[-1] + (int(row["orig_frame"]) - int(previous["orig_frame"])) / source_fps)
            else:
                times.append(times[-1] + 1 / config.FPS)
            previous = row
    return times


def renumber(frames):
    """Video sources number frames in source time; the pipeline counts processed frames from 1."""
    return ((i, t, image) for i, (_, t, image) in enumerate(frames, 1))


def compose_panes(panes):
    """Two panes side by side; three or four in a 2x2 grid with black filling the empty cell."""
    if len(panes) == 2:
        return np.hstack(panes)
    cells = list(panes) + [np.zeros_like(panes[0])] * (4 - len(panes))
    return np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])


def prefetch(items, work, depth=3):
    """(item, work(item)) for each item; iterating items and work run in a background thread up to depth items ahead
    (frame decoding and GPU inference release the GIL, so they overlap with the caller's CPU work)."""
    q, stop, end = queue.Queue(depth), threading.Event(), object()

    def produce():
        try:
            for item in items:
                result = (item, work(item))
                while not stop.is_set():
                    try:
                        q.put(result, timeout=.1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    return
            q.put(end)
        except BaseException as exc:  # noqa: BLE001
            q.put(exc)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    try:
        while True:
            got = q.get()
            if got is end:
                return
            if isinstance(got, BaseException):
                raise got
            yield got
    finally:
        stop.set()


def open_frames(stack, seq, cams, videos):
    """Synchronised (frame number, [image per camera]) from the dataset frames or from one video per camera."""
    sources = [stack.enter_context(open_source(argparse.Namespace(video=str(videos[c]) if videos else None,
                                                                   seq=seq, cam=c))) for c in cams]
    streams = [renumber(s[3]) for s in sources] if videos else [s[3] for s in sources]
    return align_frames(streams, cams, strict=not videos)


class GridWriter:
    """Dörtlü görüntüyü doğrudan H.264'e yazar."""

    def __init__(self, path, times):
        self.path, self.times, self.proc, self.written = path, times, None, 0

    def write(self, frame, grid):
        if self.proc is None:
            h, w = grid.shape[:2]
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r",
                 str(config.FPS), "-i", "-", "-c:v", "h264_mf", "-b:v", "6M", "-g", "10", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        repeat = max(1, round(self.times[frame] * config.FPS) - self.written) if frame < len(self.times) else 1
        for _ in range(repeat):
            self.proc.stdin.write(grid.tobytes())
        self.written += repeat

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
            self.proc = None
