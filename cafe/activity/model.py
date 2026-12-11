import torch
from torch import nn

CLASSES = ["Working", "Eating", "Fighting", "Queueing", "Other"]
# GT sınıfı -> grup sınıfı: 1 Queueing, 2 Ordering, 3 Eating, 4 Working, 5 Fighting, 6 Selfie, 7 Individual
CLS_INDEX = {4: 0, 3: 1, 5: 2, 1: 3, 2: 3, 6: 4, 7: 4}
INDIV_CLS = 7
SMOOTH = 10  # çıkarımda kişinin son SMOOTH penceresinin olasılık ortalaması
N_BASE = 27  # pencerede maskesiz ilk N_BASE özellik (üst gövde noktaları)


class GroupNet(nn.Module):
    """Kişi kodlayıcısı (2x Conv1d + BiLSTM + ortalama/maks havuz + FC) üzerinde iki başlık: kişi başına posture (2) ve
    grup başına aktivite. Grup başlığı, üye gömmeleri üzerinde self-attention ve ortalama/maks havuzdur."""

    def __init__(self, n_in, n_classes=5, conv=64, hidden=64, fc=128, heads=4, dropout=(0.2, 0.3)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_in, conv, 3, padding=1), nn.BatchNorm1d(conv), nn.ReLU(), nn.Dropout(dropout[0]),
            nn.Conv1d(conv, conv, 3, padding=1), nn.BatchNorm1d(conv), nn.ReLU(),
        )
        self.lstm = nn.LSTM(conv, hidden, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(4 * hidden, fc), nn.ReLU(), nn.Dropout(dropout[1]))
        self.posture = nn.Linear(fc, 2)
        self.attn = nn.MultiheadAttention(fc, heads, batch_first=True)
        self.norm = nn.LayerNorm(fc)
        self.group = nn.Linear(2 * fc, n_classes)

    def embed(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.fc(torch.cat([h.mean(1), h.max(1).values], 1))

    def group_logits(self, x, sizes):
        """x: grupların üye pencereleri art arda, sizes: grup başına üye sayısı."""
        h = self.embed(x)
        g = torch.repeat_interleave(torch.arange(len(sizes), device=x.device), sizes)
        offset = torch.cumsum(sizes, 0) - sizes
        m = torch.arange(len(h), device=x.device) - offset[g]
        pad = h.new_zeros(len(sizes), int(sizes.max()), h.shape[1])
        empty = torch.ones(pad.shape[:2], dtype=torch.bool, device=x.device)
        pad[g, m], empty[g, m] = h, False
        a, _ = self.attn(pad, pad, pad, key_padding_mask=empty)
        z = self.norm(pad + a)
        mean = z.masked_fill(empty[..., None], 0).sum(1) / sizes[:, None]
        top = z.masked_fill(empty[..., None], -1e9).max(1).values
        return self.group(torch.cat([mean, top], 1))
