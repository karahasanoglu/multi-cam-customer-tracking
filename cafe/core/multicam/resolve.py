"""Kimlik adımı: ortak kimlikler toplanan bütün kanıtla belirlenir, personel bulunur ve birleştirilir."""
import json
from collections import Counter

import pandas as pd

from cafe import config
from cafe.core.multicam import offline_ids, qa, staff, tracklet_ids
from cafe.core.tracking import zones


def resolve_ids(records, evidence, matcher_merges, relabels, scene_cuts, clock, seq, areas, model, cluster_cfg,
                details, folder=None, log=print):
    """Kimlik adımı: ortak kimlikler bütün kanıtla yeniden belirlenir (tracklet_ids; model None ise offline_ids),
    personel bulunur (kayıt ya da kasa arkası) ve birleştirilir, personele katılmış oturan parçalar ayrılır.
    records: (kare, kamera, yerel, ham kimlik, yerel masa, ortak masa, duruş, bölge, ham kutu). Dönüş: (her kayıt
    için kimlik, personel kimlikleri). details güncellenir; folder verilirse qa.json yazılır."""
    raw_ids = pd.DataFrame([r[:4] for r in records], columns=["frame", "camera", "local_id", "gid"])
    staff_ids = set()
    if model:
        corrected, report = tracklet_ids.assign(raw_ids, evidence, model, relabels, scene_cuts,
                                                clock, cfg=cluster_cfg,
                                                staff=staff.zone_observations(pd.DataFrame(
                                                    [(r[0], r[1], r[2], *r[8]) for r in records],
                                                    columns=["frame", "camera", "local_id", "x1", "y1",
                                                             "x2", "y2"]), seq))
        corrected = pd.Series(corrected, index=raw_ids.index)
    else:
        corrected, report = offline_ids.correct(raw_ids, matcher_merges, relabels, config.FPS)
    if folder is not None:
        details["qa"] = qa.compute(raw_ids, corrected.to_numpy(), evidence, clock, scene_cuts)
        (folder / "qa.json").write_text(json.dumps(details["qa"], indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    report["id_changes_in_local_tracks"] = dict(before=offline_ids.id_changes(raw_ids, raw_ids.gid),
                                                after=offline_ids.id_changes(raw_ids, corrected))
    details["id_corrections"] = report
    registry = staff.load_registry(staff.venue_of(seq))
    if registry["people"]:
        ids = raw_ids.assign(global_id=corrected.to_numpy())
        found = staff.detect(staff.prototypes(evidence, ids[ids.global_id != tracklet_ids.NO_ID]),
                             registry)
        staff_ids.update(found)
        details["staff"] = {str(g): v for g, v in found.items()}
        log("personel:", {f"G{g}": v["name"] for g, v in found.items()} or "yok")
    behind, seen = Counter(), Counter()
    for (idx, c, local, _, *rest), gid in zip(records, corrected):
        if gid != tracklet_ids.NO_ID:
            seen[gid] += 1
            behind[gid] += zones.is_staff(areas[c], rest[-1])
    counter_staff = {int(g) for g, n in seen.items() if n >= config.STAFF_MIN_FRAMES
                     and behind[g] >= config.STAFF_MIN_RATIO * n} - set(staff_ids)
    if counter_staff:
        staff_ids.update(counter_staff)
        details.setdefault("staff", {}).update({str(g): {"name": "kasa arkası"} for g in counter_staff})
        log("kasa arkasındaki personel:", sorted(f"G{g}" for g in counter_staff))
    if staff_ids:
        merged, staff_report = staff.consolidate(
            raw_ids, corrected.to_numpy(), [zones.is_staff(areas[r[1]], r[-1]) for r in records],
            {int(g): v["name"] for g, v in details["staff"].items()}, evidence, registry)
        corrected = pd.Series(merged, index=raw_ids.index)
        staff_ids.intersection_update(staff_report["staff"])
        details["staff"] = {g: v for g, v in details["staff"].items() if int(g) in staff_ids}
        details["staff_consolidation"] = staff_report
        log("personel birleştirme:", staff_report)
    piece, sat = Counter(), Counter()
    for (idx, c, local, _, table, _s, posture, *_r), gid in zip(records, corrected):
        if gid in staff_ids:
            piece[c, local, gid] += 1
            sat[c, local, gid] += table is not None and posture == "Sitting"
    seated_pieces = {k for k, n in piece.items() if sat[k] >= .5 * n}
    if seated_pieces:
        corrected = pd.Series([tracklet_ids.NO_ID if (r[1], r[2], g) in seated_pieces else g
                               for r, g in zip(records, corrected)], index=raw_ids.index)
        log("personelden ayrılan oturan parçalar:",
              sorted(f"cam{c}:{l} (G{g})" for c, l, g in seated_pieces))
    return corrected.to_numpy(), staff_ids
