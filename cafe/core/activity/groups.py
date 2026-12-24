"""Grup aktivitesinin canlı ve çevrimdışı ortak adımları: gömme, grup başlığı, masa etiketi."""
import numpy as np
import torch

from cafe import config
from cafe.core.activity.model import SMOOTH

STEP = 6  # aktivite verisinde ardışık 5 fps kareleri arası kaynak kare farkı
UPPER = [5, 6, 7, 8, 9, 10]  # omuz, dirsek, bilek


def visibility(kpts):
    """Üst gövde görünürlüğü: baş (en güvenli yüz noktası) ve kol noktalarının güven ortalaması."""
    return np.concatenate([kpts[:, :5, 2].max(1, keepdims=True), kpts[:, UPPER, 2]], 1).mean(1)


@torch.no_grad()
def embed_all(net, x):
    return torch.cat([net.embed(x[s:s + 4096]) for s in range(0, len(x), 4096)])


@torch.no_grad()
def group_head(net, h, sizes):
    """GroupNet.group_logits'in gömmelerden sonraki kısmı (gömmeler bir kez hesaplanır)."""
    sizes = torch.tensor(sizes)
    g = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    offset = torch.cumsum(sizes, 0) - sizes
    m = torch.arange(len(h)) - offset[g]
    pad = h.new_zeros(len(sizes), int(sizes.max()), h.shape[1])
    empty = torch.ones(pad.shape[:2], dtype=torch.bool)
    pad[g, m], empty[g, m] = h, False
    a, _ = net.attn(pad, pad, pad, key_padding_mask=empty)
    z = net.norm(pad + a)
    mean = z.masked_fill(empty[..., None], 0).sum(1) / sizes[:, None]
    top = z.masked_fill(empty[..., None], -1e9).max(1).values
    return net.group(torch.cat([mean, top], 1)).softmax(1).numpy()


def table_labels(frames, probs):
    """Bir masanın kare dizisindeki olasılıklar -> (sınıf, olasılık) dizisi."""
    order = np.argsort(frames)
    frames, probs = np.asarray(frames)[order], np.asarray(probs)[order]
    half = SMOOTH // 2
    c = np.vstack([np.zeros((1, probs.shape[1])), np.cumsum(probs, 0)])
    lo, hi = np.maximum(np.arange(len(probs)) - half, 0), np.minimum(np.arange(len(probs)) + half + 1, len(probs))
    avg = (c[hi] - c[lo]) / (hi - lo)[:, None]
    label = avg.argmax(1)
    shortest = config.ACT_MIN_SEC * config.FPS
    while True:
        cuts = np.flatnonzero(np.diff(label)) + 1
        parts = np.split(np.arange(len(label)), cuts)
        if len(parts) < 2:
            break
        n = [len(q) for q in parts]
        k = int(np.argmin(n))
        if n[k] >= shortest:
            break
        left = parts[k - 1] if k > 0 else None
        right = parts[k + 1] if k + 1 < len(parts) else None
        into = left if right is None or (left is not None and len(left) >= len(right)) else right
        label[parts[k]] = label[into[0]]
    return dict(zip(frames.tolist(), zip(label.tolist(), avg[np.arange(len(label)), label].tolist())))
