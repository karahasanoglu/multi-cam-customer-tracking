"""Pose cache'i 5 fps zaman çizelgesine (6 orijinal karede bir) taşır, en çok MAX_GAP karelik boşlukları enterpole eder.

    python action_recognition/prep/resample.py [--extra]
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEP = 6
MAX_GAP = 18


def bracket(src, t):
    right = np.searchsorted(src, t)
    exact = src[right] == t
    left = np.where(exact, right, right - 1)
    span = src[right] - src[left]
    w = np.where(exact, 0.0, (t - src[left]) / np.maximum(span, 1))
    return left, right, w, span


def resample_track(rows):
    src = rows["frame"].astype(int)
    target = np.arange(src[0], src[-1] + 1, STEP)
    left, right, w, span = bracket(src, target)
    keep = span <= MAX_GAP
    left, right, w, target = left[keep], right[keep], w[keep], target[keep]

    def lerp(a):
        ww = w.reshape(-1, *[1] * (a.ndim - 1))
        return a[left] * (1 - ww) + a[right] * ww

    matched = rows["matched"][left] & rows["matched"][right]
    kpts = lerp(rows["kpts"])
    kpts[:, :, 2] = np.minimum(rows["kpts"][left, :, 2], rows["kpts"][right, :, 2])
    kpts[~matched] = 0
    nearest = np.where(w < 0.5, left, right)
    return {
        "track": rows["track"][left],
        "frame": target,
        "gt_box": lerp(rows["gt_box"]),
        "det_box": np.where(matched[:, None], lerp(rows["det_box"]), lerp(rows["gt_box"])),
        "kpts": kpts,
        "matched": matched,
        "cls": rows["cls"][nearest],
        "group": rows["group"][nearest],
        "interp": ~np.isin(target, src),
    }


def resample_clip(d):
    out = []
    for t in np.unique(d["track"]):
        idx = np.where(d["track"] == t)[0]
        idx = idx[np.argsort(d["frame"][idx])]
        out.append(resample_track({k: d[k][idx] for k in d.files}))
    dtypes = {"track": np.int16, "frame": np.int16, "gt_box": np.float32, "det_box": np.float32, "kpts": np.float32,
              "matched": bool, "cls": np.int8, "group": np.int8, "interp": bool}
    return {k: np.concatenate([o[k] for o in out]).astype(v) for k, v in dtypes.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    base = a.data / "extra" if a.extra else a.data
    out = base / "pose_5fps"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((base / "pose_cache").glob("*.npz"))
    n_in = n_out = n_interp = 0
    for f in files:
        d = np.load(f)
        r = resample_clip(d)
        np.savez_compressed(out / f.name, **r)
        n_in += len(d["track"])
        n_out += len(r["track"])
        n_interp += int(r["interp"].sum())
    print(f"{len(files)} dosya: {n_in} satır -> {n_out} satır ({n_interp} enterpole) -> {out}")


if __name__ == "__main__":
    main()
