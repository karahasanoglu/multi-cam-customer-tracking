"""GroupNet yükleme ve girdi normalizasyonu (cafe/core/activity/report.py ve canlı işleme kullanır)."""
import numpy as np
import torch

from cafe import config
from cafe.core.activity.model import CLASSES, N_BASE, GroupNet

GROUPNET = config.GROUPNET_MODEL


def load_groupnet(path=GROUPNET):
    """(model, mean, std)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = GroupNet(ck["n_in"], n_classes=len(CLASSES))
    net.load_state_dict({k: v for k, v in ck["model"].items() if k.split(".")[0] in dict(net.named_children())})
    return net.eval(), ck["mean"], ck["std"]


def normalize(x, mean, std):
    """Eğitimdeki ön işlemle aynı: geçerli değerler z-skor, geçersizler 0."""
    nf = len(mean)
    valid = np.concatenate([x[..., :N_BASE] != 0, x[..., nf:] > 0.5], -1)
    x[..., :nf] = np.where(valid, (x[..., :nf] - mean) / std, 0)
    return x
