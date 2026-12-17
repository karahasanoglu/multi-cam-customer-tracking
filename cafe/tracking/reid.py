import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from boxmot.reid.backbones.registry import build_backbone
from scipy.optimize import linear_sum_assignment

from cafe import config


class ReID:
    """Kişi kırpıntılarından OSNet ile birim uzunlukta 512 boyutlu görünüş vektörü çıkarır."""

    def __init__(self, device, path=None):
        """path: OSNet ağırlıkları (varsayılan config.REID_MODEL); mimari dosya adından, örn. osnet_ibn_x1_0_msmt17.pt ->
        osnet_ibn_x1_0."""
        self.device = "cuda" if device == 0 else "cpu"
        path = Path(path or config.REID_MODEL)
        arch = re.match(r"(.*_x\d+_\d+)", path.stem)[1]
        model = build_backbone(arch, num_classes=1, pretrained=False, loss="triplet")
        state = {k: v for k, v in torch.load(path, map_location="cpu", weights_only=True).items()
                 if not k.startswith("classifier.")}
        keys = model.load_state_dict(state, strict=False)
        invalid = [k for k in keys.missing_keys + keys.unexpected_keys if not k.startswith("classifier.")]
        if invalid:
            raise ValueError(f"OSNet ağırlıkları modelle uyuşmuyor: {invalid}")
        self.half = self.device == "cuda"
        self.model = model.to(self.device).eval()
        if self.half:
            self.model.half()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @staticmethod
    def _crops(frame, boxes):
        h, w = frame.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes[:, :4]:
            x1 = min(int(max(0, x1)), max(0, w - 2))
            y1 = min(int(max(0, y1)), max(0, h - 2))
            x2 = int(min(w, max(x2, x1 + 2)))
            y2 = int(min(h, max(y2, y1 + 2)))
            crops.append(cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (128, 256)), cv2.COLOR_BGR2RGB))
        return crops

    @torch.no_grad()
    def _embed(self, crops):
        x = torch.from_numpy(np.stack(crops)).to(self.device).permute(0, 3, 1, 2).float().div(255)
        x = (x - self.mean) / self.std
        x = self.model(x.half() if self.half else x).float()
        return F.normalize(x, dim=1).cpu().numpy()

    def __call__(self, frame, boxes):
        if len(boxes) == 0:
            return np.zeros((0, 512), np.float32)
        return self._embed(self._crops(frame, boxes))

    def many(self, frames, boxes):
        """__call__ for several frames (one per camera) in one forward pass: [(N_i, 512)]."""
        crops = [self._crops(f, b) if len(b) else [] for f, b in zip(frames, boxes)]
        sizes = [len(c) for c in crops]
        if not sum(sizes):
            return [np.zeros((0, 512), np.float32) for _ in sizes]
        emb = self._embed([c for cs in crops for c in cs])
        return np.split(emb, np.cumsum(sizes)[:-1])


class Relinker:
    """Yeni track'i ilk `window` karesinde, son `gap_sec` içinde kaybolmuş ve yürüme mesafesindeki track'lerle
    görünüşe göre eşler; eşleşirse eski ID'yi verir."""

    def __init__(self, fps, sim, gap_sec, speed, window, gallery, max_age, enabled=True):
        """enabled=False: hiç bağlamaz (yalnız ID ve süre defteri tutar). Örtüşmede izi bölmek yanlış birleştirmekten
        iyidir; kısa ve temiz izler kameralar arası kümelemede (tracklet_ids) birleştirilir, yanlış bağ ise geri alınamaz."""
        self.fps, self.sim, self.speed, self.window, self.gallery = fps, sim, speed, window, gallery
        self.enabled = enabled
        self.gap = round(gap_sec * fps)
        self.keep = max(max_age, self.gap)
        self.raw_last, self.recent = {}, {}
        self.merges, self.expired = {}, set()
        self.mapping, self.gal, self.last, self.age = {}, defaultdict(list), {}, Counter()
        self.fresh, self.next_id = set(), 0
        self.coexisted = set()

    def _new_id(self):
        self.next_id += 1
        return self.next_id

    def __call__(self, idx, tracks):
        """tracks: [(tracker id, kutu, ReID vektörü)]. Dönüş: aynı sırayla çıktı ID'leri (1'den sıralı)."""
        self.merges.clear()
        self.expired.clear()
        for rid, last in list(self.raw_last.items()):
            if idx - last > self.keep + 1:
                del self.raw_last[rid], self.mapping[rid], self.age[rid]
                self.fresh.discard(rid)
        for oid, (last, _) in list(self.last.items()):
            if idx - last > self.keep + 1:
                del self.last[oid], self.gal[oid]
                self.expired.add(oid)
        if self.expired:
            self.coexisted = {pair for pair in self.coexisted if pair[0] not in self.expired and pair[1] not in self.expired}
        self.recent = {oid: f for oid, f in self.recent.items() if idx - f <= self.gap}
        groups = defaultdict(list)
        for rid, box, emb in tracks:
            if rid not in self.mapping:
                self.mapping[rid] = self._new_id()
                self.fresh.add(rid)
            groups[self.mapping[rid]].append((rid, emb))
        for oid, group in groups.items():
            if len(group) < 2:
                continue
            gallery = np.mean(self.gal[oid], axis=0)
            group.sort(key=lambda item: (self.raw_last.get(item[0], -1),
                                         float(item[1] @ gallery), -item[0]), reverse=True)
            for rid, _ in group[1:]:
                self.mapping[rid] = self._new_id()
                self.fresh.discard(rid)
        new = []
        for rid, box, emb in tracks:
            self.age[rid] += 1
            self.raw_last[rid] = idx
            if self.age[rid] <= self.window and rid in self.fresh:
                new.append((rid, box, emb))
        active = {self.mapping[rid] for rid, _, _ in tracks}
        cands = sorted(self.recent.keys() - active)
        if self.enabled and new and cands:
            self._link(idx, sorted(new, key=lambda item: item[0]), cands)
        out = []
        for rid, box, emb in tracks:
            o = self.mapping[rid]
            self.gal[o] = (self.gal[o] + [emb])[-max(self.gallery, self.window):]
            self.recent[o] = idx
            self.last[o] = (idx, box)
            out.append(o)
        present = sorted(set(out))
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                self.coexisted.add((a, b))
        return out

    def _link(self, idx, new, cands):
        cost = np.full((len(new), len(cands)), np.inf)
        for i, (rid, box, emb) in enumerate(new):
            own = self.mapping[rid]
            q = np.mean([emb] + self.gal[own][-self.window:], 0)
            q = q / (np.linalg.norm(q) + 1e-9)
            for j, o in enumerate(cands):
                if (min(own, o), max(own, o)) in self.coexisted:
                    continue
                f, b = self.last[o]
                moved = np.hypot((box[0] + box[2] - b[0] - b[2]) / 2, box[3] - b[3])
                if moved > (b[3] - b[1]) * (0.5 + self.speed * (idx - f) / self.fps):
                    continue
                s = (np.stack(self.gal[o][-self.gallery:]) @ q).mean()
                if s >= self.sim:
                    cost[i, j] = 1 - s
        finite = np.where(np.isfinite(cost), cost, 9.0)
        for i, j in zip(*linear_sum_assignment(finite)):
            if np.isfinite(cost[i, j]):
                rid, o = new[i][0], cands[j]
                own = self.mapping[rid]
                self.merges[own] = o
                self.recent.pop(own, None)
                for alias in self.mapping:
                    if self.mapping[alias] == own:
                        self.mapping[alias] = o
                        self.fresh.discard(alias)
                self.gal[o] += self.gal.pop(own, [])
                self.last.pop(own, None)
                updated = set()
                for a, b in self.coexisted:
                    na = o if a == own else a
                    nb = o if b == own else b
                    if na != nb:
                        updated.add((min(na, nb), max(na, nb)))
                self.coexisted = updated
