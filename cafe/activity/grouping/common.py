"""Çıkarım script'lerinin ortak kısmı: split, GroupNet yükleme, normalizasyon, olasılıklar ve yumuşatma."""
import csv
from collections import defaultdict

import numpy as np
import torch

from cafe import config
from cafe.activity.model import CLASSES, CLS_INDEX, INDIV_CLS, N_BASE, SMOOTH, GroupNet  # noqa: F401

GROUPNET = config.GROUPNET_MODEL


def split_of(path):
    return {(cam, int(r["clip"])): r["split"] for r in csv.DictReader(open(path, encoding="utf-8"))
            for cam in config.PLACES[r["place"]]}


def load_groupnet(path=GROUPNET):
    """(model, mean, std). Eski checkpoint'lerdeki kullanılmayan başlıklar (activity, context) atlanır."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = GroupNet(ck["n_in"], n_classes=len(CLASSES))
    net.load_state_dict({k: v for k, v in ck["model"].items() if k.split(".")[0] in dict(net.named_children())})
    return net.eval(), ck["mean"], ck["std"]


def normalize(x, mean, std):
    """cafe/training/groupnet.py prep ile aynı: geçerli değerler z-skor, geçersizler 0."""
    nf = len(mean)
    valid = np.concatenate([x[..., :N_BASE] != 0, x[..., nf:] > 0.5], -1)
    x[..., :nf] = np.where(valid, (x[..., :nf] - mean) / std, 0)
    return x


@torch.no_grad()
def sit_probs(net, x):
    return np.concatenate([net.posture(net.embed(x[s:s + 4096])).softmax(1)[:, 0].numpy()
                           for s in range(0, len(x), 4096)])


@torch.no_grad()
def group_probs(net, x, members):
    """Her grubun GroupNet olasılığını üyelerinin pencerelerine yazar. members: pencere indeks listeleri."""
    out = np.zeros((len(x), len(CLASSES)), np.float32)
    for s in range(0, len(members), 1024):
        mb = members[s:s + 1024]
        idx = torch.tensor(np.concatenate(mb))
        prob = net.group_logits(x[idx], torch.tensor([len(m) for m in mb])).softmax(1).numpy()
        for m, p in zip(mb, prob):
            out[m] = p
    return out


def smooth(prob, meta):
    """Kişinin son SMOOTH penceresinin ortalaması (yalnız geçmiş). meta: (cam, clip, track, frame, ...)."""
    out = prob.copy()
    by = defaultdict(list)
    for i, (cam, clip, t) in enumerate(meta[:, :3]):
        by[(cam, clip, t)].append(i)
    for idx in by.values():
        idx = np.array(idx)[np.argsort(meta[idx, 3])]
        c = np.cumsum(prob[idx], 0)
        prev = np.vstack([np.zeros((SMOOTH, prob.shape[1])), c])[:len(idx)]
        out[idx] = (c - prev) / np.minimum(np.arange(1, len(idx) + 1), SMOOTH)[:, None]
    return out
