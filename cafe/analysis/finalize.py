"""Pencereli kimlikle biten oturumun kesin sonucu: kimlikler bütün kesitle düzeltilir, istatistik, aktivite ve video üretilir."""
import numpy as np

from cafe import config
from cafe.core.activity import report
from cafe.core.clips import run_dir
from cafe.core.multicam import tracklet_ids
from cafe.core.multicam.camera_model import table_conflicts, table_plan_centres
from cafe.core.multicam.output import complete
from cafe.core.multicam.output import finalize as write_output
from cafe.core.multicam.world_tracking import SETTINGS
from cafe.core.results import build
from cafe.core.tracking.runtime_io import staging_directory, write_metadata


def finalize(session):
    def step(name):
        if session.run.stop_event.is_set():
            raise RuntimeError("stopped")
        session.final = {"status": "running", "step": name}

    step("Refining identities over the whole clip")
    seq, cams, tracker, log = session.seq, session.cams, session.tracker, session.log
    target = run_dir(session.clip)
    folder = staging_directory(target)
    xcam = config.XCAM_REID_MODEL if config.XCAM_REID_MODEL.is_file() else None
    conflicts = table_conflicts({c: table_plan_centres(session.areas[c].get("table", {}), session.rig.cameras[c])
                                 for c in cams}, session.rig.tables)
    with tracklet_ids.overridden(session.clip.get("overrides", {})):
        model = tracklet_ids.load_model("llr")
        cfg = tracklet_ids.ClusterConfig.from_globals()
        details = dict(sequence=seq, cameras=cams, calibration=str(config.seq_config(seq, "cameras")),
                       reid=str(config.REID_MODEL), xcam_reid=str(xcam) if xcam else None, id_mode="offline",
                       output_lag_frames=None, id_method="tracklet", pair_model="llr", cluster_config=cfg.to_dict(),
                       settings=SETTINGS, frames=0, fps=config.FPS, table_conflicts=conflicts, videos={},
                       device="cuda" if session.device == 0 else "cpu", status="running", source="live")
        write_metadata(folder, details)
        records = [(r[0], r[2], r[3], r[4], r[5], r[6], r[7], r[8], np.asarray(r[9:13])) for r in log.rows]
        keypoints = [(f, c, l, k) for (f, c, l), k in log.keypoints.items()]
        shown_ids, counts = set(), {"rows": 0}
        try:
            write_output(folder, seq, cams, {}, session.run.processed, records, keypoints, tracker.evidence,
                         tracker.matcher, tracker.scene_cuts, tracker.occupancies, tracker.seated, session.times,
                         session.rig, session.areas, session.sizes, details, model, cfg, shown_ids, counts)
        except BaseException as exc:
            details.update(status="failed", error=str(exc))
            write_metadata(folder, details)
            raise
        step("Table and queue statistics")
        complete(folder, target, details, shown_ids, counts, tracker.matcher, tracker.scene_cuts)
    step("Group activity and result video")
    report.produce(target)
    step("Dashboard data")
    build.build_one(target)
    session.final = {"status": "done", "step": ""}
