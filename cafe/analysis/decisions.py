"""Son saniyelerin penceresinde masa / sıra kararları ve masaların grup aktivitesi."""
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from cafe import config
from cafe.analysis.run_state import COLS
from cafe.core.activity.features.features import HALF, clip_features
from cafe.core.activity.features.windows import CENTER, MIN_MATCHED, N_BASE, W
from cafe.core.activity.groups import STEP, embed_all, group_head, table_labels, visibility
from cafe.core.activity.grouping.common import CLASSES, normalize
from cafe.core.multicam import table_stats

MIN_SIT_SEC = 5.0
PROB_LAG = 10          # kare; masa olasılığı bu kadar ileriyi gören durumla hesaplanır
LABEL_SPAN = (40, 20)  # kare; masa etiketi bu aralıktaki olasılıklardan (geri, ileri)


class DecisionMaker:
    def __init__(self, cams, run, log, link, tracker, groupnet, multi_queue):
        self.cams, self.run, self.log, self.link, self.tracker = cams, run, log, link, tracker
        self.net, self.mean, self.std = groupnet
        self.multi_queue = multi_queue
        self.frames = {}                    # kare -> {numara: (durum, masa)}
        self.embedded, self.visible = {}, {}
        self.embedded_to, self.prob_to = 0, 0
        self.table_prob = defaultdict(dict)

    def decide(self, last, final=False):
        t0 = time.perf_counter()
        df, first = self._window(last)
        t = df[(df.global_id != 0) & ~df.global_id.isin(self.link.view.staff)].copy()
        if t.empty:
            return
        self._states(t, first)
        self.run.timing["stats"] += time.perf_counter() - t0
        t1 = time.perf_counter()
        self._embed(df, last, final)
        self._table_probabilities(last, final)
        self.run.timing["activity"] += time.perf_counter() - t1

    def at(self, frame):
        """Karenin kararı; henüz verilmediyse son karar."""
        found = self.frames.get(frame)
        if found is None:
            earlier = [k for k in list(self.frames) if k < frame]
            found = self.frames[max(earlier)] if earlier else {}
        return found

    def table_label(self, table, f):
        probs = self.table_prob.get(table, {})
        frames = [k for k in range(f - LABEL_SPAN[0], f + LABEL_SPAN[1] + 1) if k in probs]
        if not frames:
            return None
        at = f if f in probs else min(frames, key=lambda k: abs(k - f))
        k, p = table_labels(frames, [probs[k] for k in frames])[at]
        return CLASSES[k], round(float(p), 2)

    def _window(self, last):
        first = max(1, last - self.run.window)
        start = self.log.row_start[first]
        rows = self.log.rows[start:]
        df = pd.DataFrame(rows, columns=COLS)
        with self.link.lock:
            df["global_id"] = [self.link.view(start + j, r[2], r[3], r[4]) for j, r in enumerate(rows)]
        return df, first

    def _states(self, t, first):
        durations = table_stats.frame_durations(t)
        times = t.groupby("frame").time_sec.first().sort_index()
        start, end = float(times.min()), float(times.max() + durations.iloc[-1])
        with self.tracker.evidence_lock:
            rows = [a for a in self.tracker.evidence.rows[-(self.run.window + 5):] if len(a) and a[0, 0] >= first]
        heights = table_stats.shoulder_heights(t, np.concatenate(rows)) if rows else None
        t, _, seat_rows, _ = table_stats.seats(t, durations, times, start, end, MIN_SIT_SEC, heights)
        _, queue_rows = table_stats.queue_sessions(t, durations, times, start, end, config.QUEUE_MIN_SEC, self.multi_queue)
        state = table_stats.state_table(t, times, seat_rows, queue_rows)
        state = state[state.frame > self.run.emitted]
        for f, g in state.groupby("frame"):
            self.frames[int(f)] = {int(k): (d, None if pd.isna(m) else int(m))
                                   for k, d, m in zip(g.global_id, g.durum, g.masa)}

    def _embed(self, df, last, final):
        """Penceresi tamamlanan satırların kişi gömmeleri."""
        top = last if final else last - (W - 1 - CENTER)
        if top <= self.embedded_to:
            return
        xs, keys = [], []
        context = df[df.frame > self.embedded_to - CENTER - HALF - 1]
        for c in self.cams:
            rows = context[context.camera == c]
            if rows.empty:
                continue
            k = np.stack([self.log.keypoints[(f, c, l)] for f, l in zip(rows.frame, rows.local_id)])
            pose = {"track": rows.local_id.to_numpy(), "frame": rows.frame.to_numpy() * STEP,
                    "det_box": rows[["x1", "y1", "x2", "y2"]].to_numpy(np.float32), "kpts": k,
                    "matched": np.ones(len(rows), bool)}
            X, M = clip_features(pose)
            x = np.concatenate([X, M[:, N_BASE:].astype(np.float32)], 1)
            vis = visibility(k)
            frames = rows.frame.to_numpy()
            for tid in np.unique(pose["track"]):
                idx = np.where(pose["track"] == tid)[0]
                idx = idx[np.argsort(frames[idx])]
                breaks = np.where(np.diff(frames[idx]) != 1)[0] + 1
                for run in np.split(idx, breaks):
                    padded = np.concatenate([np.full(CENTER, -1), run, np.full(W - 1 - CENTER, -1)])
                    for j in range(len(run)):
                        f = int(frames[run[j]])
                        if not self.embedded_to < f <= top:
                            continue
                        sel = padded[j:j + W]
                        if (sel >= 0).sum() < MIN_MATCHED:
                            continue
                        w = np.zeros((W, x.shape[1]), np.float32)
                        w[sel >= 0] = x[sel[sel >= 0]]
                        xs.append(w)
                        keys.append((f, c, int(tid)))
                        self.visible[(f, c, int(tid))] = float(vis[run[j]])
        if xs:
            with torch.no_grad():
                h = embed_all(self.net, torch.tensor(normalize(np.stack(xs), self.mean, self.std)))
            for key, v in zip(keys, h):
                self.embedded[key] = v
        self.embedded_to = top

    def _table_probabilities(self, last, final):
        """Durumu yeterince ileriyi görmüş karelerde masa gruplarının aktivite olasılığı."""
        upto = last if final else last - PROB_LAG
        if upto <= self.prob_to:
            return
        groups = defaultdict(list)
        for f in range(self.prob_to + 1, upto + 1):
            decided = self.frames.get(f, {})
            for c, items in self.log.entries.get(f, {}).items():
                for local, raw, _, i in items:
                    if (f, c, local) not in self.embedded:
                        continue
                    g = self.link.view(i, c, local, raw)
                    d = decided.get(g) if g else None
                    if d and d[0] == "masa":
                        groups[(f, c, d[1])].append((g, (f, c, local)))
        if groups:
            members = list(groups.items())
            probs = group_head(self.net, torch.stack([self.embedded[k] for _, m in members for _, k in m]),
                               [len(m) for _, m in members])
            person = defaultdict(list)
            for ((f, c, table), m), p in zip(members, probs):
                for g, k in m:
                    person[(f, g, table)].append((p, self.visible[k] * len(m) + 1e-6))
            table_frames = defaultdict(lambda: defaultdict(list))
            for (f, g, table), items in person.items():
                w = np.array([x[1] for x in items])
                table_frames[table][f].append((np.stack([x[0] for x in items]) * w[:, None]).sum(0) / w.sum())
            for table, by_frame in table_frames.items():
                for f, ps in by_frame.items():
                    self.table_prob[table][f] = np.mean(ps, 0)
        self.prob_to = upto
