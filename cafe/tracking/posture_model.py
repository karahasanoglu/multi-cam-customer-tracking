from collections import defaultdict

import numpy as np
import torch
from torch import nn

LABELS = ["Sitting", "Standing"]
WINDOW = 15  # 5 fps'te 3 sn
KPT_CONF_THR = 0.3
FRAME_H = 1080
N_FEATURES = 57
SWITCH_CONF = 0.7  # histerezis: etiket ancak yeni karar bu güvenle
SWITCH_FRAMES = 2  # bu kadar kare üst üste gelirse değişir


def features(boxes, kpts, matched):
    """boxes (T, 4) xyxy, kpts (T, 17, 3), matched (T,) -> (T, 57). Hareket özellikleri bir önceki kareye göre."""
    boxes = boxes.astype(np.float32)
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 1.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    visible = (kpts[:, :, 2] >= KPT_CONF_THR) & matched[:, None]
    kx = np.where(visible, (kpts[:, :, 0] - boxes[:, None, 0]) / w[:, None], 0)
    ky = np.where(visible, (kpts[:, :, 1] - boxes[:, None, 1]) / h[:, None], 0)
    conf = np.where(matched[:, None], kpts[:, :, 2], 0)

    foot = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)
    d_foot = np.zeros_like(foot)
    d_foot[1:] = (foot[1:] - foot[:-1]) / h[1:, None]
    d_h = np.zeros_like(h)
    d_h[1:] = (h[1:] - h[:-1]) / h[1:]

    geo = np.stack([h / w, h / FRAME_H, d_foot[:, 0], d_foot[:, 1], d_h, matched.astype(np.float32)], 1)
    return np.concatenate([kx, ky, conf, geo], 1).astype(np.float32)


class PostureLSTM(nn.Module):
    """LSTM ve ardından tam bağlı katmanlar: örn. hidden=64, head=(32, 16, 4) -> 64-32-16-4-2."""

    def __init__(self, hidden=64, layers=1, head=()):
        super().__init__()
        self.register_buffer("mean", torch.zeros(N_FEATURES))
        self.register_buffer("std", torch.ones(N_FEATURES))
        self.lstm = nn.LSTM(N_FEATURES, hidden, layers, batch_first=True)
        sizes = [hidden, *head]
        blocks = [m for a, b in zip(sizes, sizes[1:]) for m in (nn.Linear(a, b), nn.ReLU())]
        self.head = nn.Sequential(*blocks, nn.Linear(sizes[-1], len(LABELS)))

    def forward(self, x):
        out, _ = self.lstm((x - self.mean) / self.std)
        return self.head(out)

    @torch.no_grad()
    def predict_last(self, windows):
        """windows: aynı uzunlukta (N, L, 57) pencereler -> son karenin (etiket indeksi, olasılık)."""
        probs = self(windows).softmax(-1)[:, -1]
        conf, idx = probs.max(-1)
        return idx, conf


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = PostureLSTM(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval()


@torch.no_grad()
def predict_tracks(model, xs, device, batch=4096):
    """xs: track başına (T, 57) özellik. Her karede o kareye kadar son WINDOW kareye bakarak karar verir.
    Dönüş: track başına (etiketler, güvenler). Aynı uzunluktaki pencereler toplu işlenir."""
    by_len = defaultdict(list)
    for ti, x in enumerate(xs):
        for i in range(len(x)):
            w = x[max(0, i + 1 - WINDOW):i + 1]
            by_len[len(w)].append((ti, i, w))
    labels = [[None] * len(x) for x in xs]
    confs = [np.zeros(len(x), np.float32) for x in xs]
    for items in by_len.values():
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]
            idx, conf = model.predict_last(torch.from_numpy(np.stack([w for _, _, w in chunk])).to(device))
            for (ti, i, _), k, c in zip(chunk, idx.tolist(), conf.tolist()):
                labels[ti][i], confs[ti][i] = LABELS[k], c
    return labels, confs


class Hysteresis:
    """Tek bir track için: etiket ancak yeni karar SWITCH_CONF'tan emin şekilde SWITCH_FRAMES kare üst üste gelirse
    değişir."""

    def __init__(self):
        self.label, self.run = None, 0

    def __call__(self, label, conf):
        if self.label is None:
            self.label = label
        elif label != self.label and conf > SWITCH_CONF:
            self.run += 1
            if self.run >= SWITCH_FRAMES:
                self.label, self.run = label, 0
        else:
            self.run = 0
        return self.label


def smooth(labels, confs):
    h = Hysteresis()
    return [h(l, c) for l, c in zip(labels, confs)]
