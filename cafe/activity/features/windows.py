"""Çıkarım pencereleri: her (track, kare) satırını ortalayan 25 karelik özellik penceresi (GroupNet girdisi)."""
import numpy as np

W, CENTER = 25, 12
MIN_MATCHED = 13  # pencerede en az bu kadar pose'u eşleşmiş kare
N_BASE = 27       # maskesiz ilk N_BASE özellik (üst gövde noktaları); kalanların geçerlilik maskesi pencereye eklenir


def padded_windows(feat, cam, clip):
    """Çıkarım için: track'in her satırını ortalayan bir pencere. Track'in dışına taşan kareler boş (geçersiz) satırla
    doldurulur; en az MIN_MATCHED eşleşmiş kare gerekir. Böylece track'in başı ve sonu da kendi
    penceresini alır. Dönüş: x (n, W, özellik), meta (cam, clip, track, orta kare, 0, -1)."""
    track, frame = feat["track"], feat["frame"]
    x = np.concatenate([feat["X"], feat["M"][:, N_BASE:].astype(np.float32)], 1)
    xs, meta = [], []
    for t in np.unique(track):
        idx = np.where(track == t)[0]
        idx = idx[np.argsort(frame[idx])]
        breaks = np.where(np.diff(frame[idx]) != 6)[0] + 1
        for run in np.split(idx, breaks):
            padded = np.concatenate([np.full(CENTER, -1), run, np.full(W - 1 - CENTER, -1)])
            for c in range(len(run)):
                rows = padded[c:c + W]
                real = rows[rows >= 0]
                if feat["matched"][real].sum() < MIN_MATCHED:
                    continue
                w = np.zeros((W, x.shape[1]), np.float32)
                w[rows >= 0] = x[real]
                xs.append(w)
                meta.append((cam, clip, int(t), int(frame[run[c]]), 0, -1))
    return np.array(xs, np.float32).reshape(-1, W, x.shape[1]), np.array(meta, np.int64).reshape(-1, 6)
