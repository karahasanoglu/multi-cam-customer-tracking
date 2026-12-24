"""Replay the live ID worker from cached detections, with a fixed publication deadline."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from cafe import config
from cafe.core.multicam import tracklet_ids as ti
from cafe.core.multicam.resolve import resolve_ids
from cafe.core.multicam.windowed_ids import TURN_SEC, WINDOW_SEC, IdView
from cafe.core.multicam.world_tracking import WorldTracker, observe
from cafe.core.tracking import zones
from cafe.core.video import source_times

KEYS = ["frame", "camera", "local_id"]
BOX = ["x1", "y1", "x2", "y2"]


def raw_assignments(evidence, times, offsets):
    """Rebuild causal WorldTracker IDs from the recorded float16 observations."""
    obs, kpts, embeddings = evidence.observations()
    matcher = WorldTracker(evidence.cams, evidence.P, config.FPS)
    raw = {}
    relabels = []
    for f, seconds in enumerate(times, 1):
        groups = {c: [] for c in evidence.cams}
        queue = {c: set() for c in evidence.cams}
        for i in range(offsets[f - 1], offsets[f]):
            row = obs[i]
            c, local = map(int, row[1:3])
            posture = {1: "Sitting", 0: "Standing"}.get(row[ti.ObsCol.POSTURE])
            table = int(row[ti.ObsCol.TABLE])
            groups[c].append(observe(local, row[3:7], kpts[i].astype(np.float32),
                                     posture, table if table >= 0 else None,
                                     embeddings[i].astype(np.float32), row[ti.ObsCol.CUT]))
            if row[ti.ObsCol.QUEUE]:
                queue[c].add(local)
        assignments = matcher.update(groups, seconds, queue)
        for c, people in groups.items():
            raw.update({(f, c, o.local_id): int(g) for o, g in zip(people, assignments[c])})
        if f % 10 == 0:
            relabels = list(matcher.relabels)
        yield raw, relabels


def slice_evidence(evidence, start, end):
    def select(table, first):
        return {key: kept for key, items in table.items()
                if (kept := [item for item in items if start <= first(item) <= end])}

    rows = evidence.all_rows()
    obs, kpts, embeddings = evidence.observations()
    keep = (obs[:, 0] >= start) & (obs[:, 0] <= end)
    return ti.Evidence._from_parts(
        evidence.cams, evidence.P, evidence.sizes, evidence.lens,
        select(evidence.frames, int), select(evidence.clean, lambda item: item[0]),
        select(evidence.drift, lambda item: item[0]),
        rows[(rows[:, 0] >= start) & (rows[:, 0] <= end)], obs[keep], kpts[keep], embeddings[keep])


def iou_matrix(left, right):
    lo = np.maximum(left[:, None, :2], right[None, :, :2])
    hi = np.minimum(left[:, None, 2:], right[None, :, 2:])
    overlap = np.maximum(hi - lo, 0).prod(axis=2)
    areas = [(boxes[:, 2:] - boxes[:, :2]).prod(axis=1) for boxes in (left, right)]
    return overlap / np.maximum(areas[0][:, None] + areas[1][None, :] - overlap, 1e-9)


def metrics(reference, predicted, same_boxes=False):
    """Global IDF1 and CLEAR-style switches within each camera at IoU >= .5."""
    counts = Counter()
    previous, last = {}, {}
    switches = 0
    groups = predicted.groupby(["frame", "camera"]).indices
    for (frame, cam), truth in reference.groupby(["frame", "camera"], sort=True):
        guesses = predicted.iloc[groups.get((frame, cam), [])]
        if guesses.empty:
            continue
        gt_ids = truth.global_id.to_numpy()
        pred_ids = guesses.global_id.to_numpy()
        if same_boxes:
            similarity = (truth.local_id.to_numpy()[:, None] == guesses.local_id.to_numpy()).astype(float)
        else:
            similarity = iou_matrix(truth[BOX].to_numpy(), guesses[BOX].to_numpy())
        valid = similarity >= .5
        first, second = valid.nonzero()
        counts.update(set(zip(gt_ids[first], pred_ids[second])))
        continuity = np.array([[previous.get((cam, g)) == (frame - 1, p) for p in pred_ids] for g in gt_ids])
        score = np.where(valid, 1 + similarity + 1000 * continuity, 0)
        first, second = linear_sum_assignment(score, maximize=True)
        for a, b in zip(first, second):
            if valid[a, b]:
                key, identity = (cam, gt_ids[a]), pred_ids[b]
                if key in last and last[key] != identity:
                    switches += 1
                last[key], previous[key] = identity, (frame, identity)
    left = {g: i for i, g in enumerate(reference.global_id.unique())}
    right = {g: i for i, g in enumerate(predicted.global_id.unique())}
    matrix = np.zeros((len(left), len(right)), dtype=int)
    for (g, p), n in counts.items():
        matrix[left[g], right[p]] = n
    tp = int(matrix[linear_sum_assignment(matrix, maximize=True)].sum())
    return {"id_switches": switches, "idf1": 2 * tp / max(1, len(reference) + len(predicted)),
            "idtp": tp, "idfn": len(reference) - tp, "idfp": len(predicted) - tp}


def ground_truth(seq, cams, end):
    root = config.DATA_DIR / seq
    path = root / "xcam_gt.json"
    if not path.is_file():
        return None
    labels = json.loads(path.read_text(encoding="utf-8"))
    people = {(int(cam), local): person for person, cameras in labels["people"].items()
              for cam, ids in cameras.items() for local in ids}
    rows = []
    for cam in cams:
        for line in (root / f"cam{cam:02d}" / "gt" / "gt_fixed.txt").read_text().splitlines():
            frame, local, x, y, w, h, *_ = map(float, line.split(","))
            frame, local = int(frame), int(local)
            if frame > end:
                continue
            intervals = labels.get("split", {}).get(str(cam), {}).get(str(local))
            person = (next((p for a, b, p in intervals if a <= frame <= b), None)
                      if intervals else people.get((cam, local)))
            if person is not None and local not in labels.get("ignore", {}).get(str(cam), []):
                rows.append((frame, cam, person, x, y, x + w, y + h))
    return pd.DataFrame(rows, columns=["frame", "camera", "global_id", *BOX])


def summary(values):
    return {name: round(float(np.percentile(values, percentile)), 3)
            for name, percentile in (("p50", 50), ("p95", 95), ("max", 100))}


def replay(folder, output, lag_sec, turn_sec):
    metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if metadata["id_method"] != "tracklet":
        raise ValueError("Replay requires an offline tracklet run.")
    seq, end = metadata["sequence"], metadata["frames"]
    seconds = source_times(seq)
    times = np.asarray(seconds[:end] if seconds else np.arange(end) / metadata["fps"])
    clock = dict(enumerate(times, 1))
    fps = metadata["fps"]
    offline = pd.read_csv(folder / "tracks.csv", keep_default_na=False)
    offline["global_id"] = pd.to_numeric(offline.global_id, errors="coerce").fillna(0).astype(int)
    offline = offline.sort_values(KEYS, kind="stable").reset_index(drop=True)
    if offline.duplicated(KEYS).any():
        raise ValueError("Expected one observation per frame, camera, and local ID.")
    evidence = ti.Evidence.load(folder / "evidence.npz")
    obs, _, _ = evidence.observations()
    if len(times) != end or not len(obs) or np.any(np.diff(times) <= 0):
        raise ValueError("Replay requires evidence and strictly increasing source times for the run.")
    offsets = np.searchsorted(obs[:, 0], np.arange(1, end + 2))
    starts = np.searchsorted(offline.frame, np.arange(1, end + 2))
    keys = list(offline[KEYS].itertuples(index=False, name=None))
    cams = evidence.cams
    areas = {}
    for c in cams:
        path = config.zones_path(seq, c)
        areas[c] = zones.load(path if path.is_file() else None, evidence.sizes[c])
    model = ti.load_model("llr" if metadata["pair_model"] == "llr" else ti.MODEL_PATH)
    defaults = ti.ClusterConfig.from_globals()
    settings = dict(metadata["cluster_config"])
    settings["llr"] = replace(defaults.llr, **settings.get("llr", {}))
    cfg = replace(defaults, **settings)
    relabels_at, records = {}, []
    raw_stream = raw_assignments(evidence, times, offsets)
    for f, (raw, relabels) in enumerate(raw_stream, 1):
        relabels_at[f] = relabels
        for row in offline.iloc[starts[f - 1]:starts[f]].itertuples(index=False):
            key = row.frame, row.camera, row.local_id
            records.append((*key, raw[key], row.local_table or None, row.shared_table or None,
                            row.posture, row.zone or None, np.array([getattr(row, c) for c in BOX])))

    def solve(first, last, recs, ev, relabels):
        cuts = [f for f in metadata["scene_cuts"] if first <= f <= last]
        return resolve_ids(recs, ev, [], relabels, cuts, clock, seq, areas, model, cfg, {},
                               log=lambda *_: None)

    t0 = time.perf_counter()
    solve(1, end, records, evidence, metadata["relabels"])
    offline_compute = time.perf_counter() - t0

    view = IdView()
    window, turn = round(WINDOW_SEC * fps), max(1, round(turn_sec * fps))
    pending = None
    done = 0
    turns = []
    emitted = []
    for f, captured in enumerate(times, 1):
        deadline = captured + lag_sec
        while True:
            if pending:
                ready, offset, last, ids, staff = pending
                if ready > deadline:
                    break
                upper = offset + len(ids)
                view.update(offset, [k[1:] for k in keys[offset:upper]],
                            [r[3] for r in records[offset:upper]], ids, staff, last)
                pending = None
            eligible = done + turn
            if eligible > end:
                break
            start_time = max(times[eligible - 1], turns[-1]["ready_sec"] if turns else 0)
            if start_time > deadline:
                break
            last = int(np.searchsorted(times, start_time, side="right"))
            first = max(1, last - window + 1)
            start, stop = starts[first - 1], starts[last]
            t0 = time.perf_counter()
            ids, staff = solve(first, last, records[start:stop], slice_evidence(evidence, first, last),
                               relabels_at[last])
            elapsed = time.perf_counter() - t0
            ready = start_time + elapsed
            turns.append(dict(first_frame=first, last_frame=last, start_sec=start_time,
                              compute_sec=elapsed, ready_sec=ready))
            pending = ready, start, last, np.asarray(ids, np.int32), staff
            done = last
            print(f"{seq}: round {len(turns)} through frame {last}/{end}, {elapsed:.2f}s", flush=True)
        for i in range(starts[f - 1], starts[f]):
            _, cam, local, raw, *_ = records[i]
            identity, source = view.lookup(i, cam, local, raw)
            view.mark(i, identity)
            emitted.append((identity, raw, source, view.rounds, view.frame, deadline,
                            int(np.searchsorted(times, deadline, side="right"))))

    result = offline.rename(columns={"global_id": "offline_id"}).join(pd.DataFrame(
        emitted, columns=["global_id", "raw_id", "id_source", "id_round", "id_last_frame",
                          "emit_sec", "processed_frame"]))
    truth = ground_truth(seq, cams, end)
    proxy = truth is None
    reference = offline[offline.global_id > 0] if proxy else truth
    predicted = result[result.global_id > 0]
    report = dict(sequence=seq, frames=end, lag_sec=lag_sec, turn_sec=turn_sec,
                  reference="offline_box_identity_proxy" if proxy else "xcam_gt",
                  offline=metrics(reference, offline[offline.global_id > 0], proxy),
                  replay=metrics(reference, predicted, proxy),
                  raw=metrics(reference, result.assign(global_id=result.raw_id).query("global_id > 0"), proxy),
                  id_sources=dict(Counter(result.id_source)),
                  replay_publication_delay_sec=summary(np.full(end, lag_sec)),
                  offline_identity_ready_delay_lower_bound_sec=summary(times[-1] + offline_compute - times),
                  offline_full_solve_sec=round(offline_compute, 3),
                  worker_compute_sec=summary([r["compute_sec"] for r in turns]) if turns else None,
                  rounds=turns)
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "replay_ids.csv", index=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rounds"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("offline_run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lag", type=float, default=5)
    parser.add_argument("--turn", type=float, default=TURN_SEC)
    args = parser.parse_args()
    if not np.isfinite([args.lag, args.turn]).all() or args.lag < 0 or args.turn <= 0:
        parser.error("lag must be nonnegative and turn must be positive")
    replay(args.offline_run, args.out, args.lag, args.turn)
