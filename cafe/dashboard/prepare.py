"""Dashboard kesitlerinin kesin (çevrimdışı) sonuçları: her kesit için çok kameralı takip (cafe/multicam/run.py), grup
aktivitesi ve sunum videosu (cafe/multicam/activity.py), sonra dashboard verisi (cafe/dashboard/build.py).
Kesitler ve ayarları cafe/dashboard/clips.json'da; çıktılar outputs/multicam/<seq>_<kameralar>_demo.

    python -m cafe.dashboard.prepare                 # hepsi
    python -m cafe.dashboard.prepare --seqs A_s01 E_s03
    python -m cafe.dashboard.prepare --build-only    # yalnız dashboard verisi
"""
import argparse
import json
from pathlib import Path

from cafe import config

CLIPS = Path(__file__).parent / "clips.json"
TAG = "demo"


def clips():
    return json.loads(CLIPS.read_text(encoding="utf-8"))["clips"]


def run_dir(clip):
    return config.OUT_DIR / "multicam" / "_".join([clip["seq"], *(f"cam{c:02d}" for c in clip["cams"]), TAG])


def track(clip):
    from cafe.multicam import run, tracklet_ids
    saved = {k: getattr(tracklet_ids, k) for k in clip.get("overrides", {})}
    try:
        for k, v in clip.get("overrides", {}).items():
            setattr(tracklet_ids, k, v)
        run.run(argparse.Namespace(seq=clip["seq"], cams=clip["cams"], cameras=None, tables=None, videos=None, tag=TAG,
                                   lag=25, online=False, reid=None, xcam_reid=None, pair_model="llr", legacy_ids=False))
    finally:
        for k, v in saved.items():
            setattr(tracklet_ids, k, v)


def activity(folder):
    from cafe.multicam import activity as act, staff, table_stats
    print("personel parçaları / ayna:", staff.refine(folder), flush=True)
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    table_stats.compute(folder, min_wait=act.QUEUE_MIN_SEC, name=folder.name)
    rows = act.predict(folder)
    rows.to_csv(folder / "activity.csv", index=False)
    (folder / "activity_stats.json").write_text(json.dumps(act.stats(rows), indent=1, ensure_ascii=False),
                                                encoding="utf-8")
    act.render(folder, rows, info)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seqs", nargs="*")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--no-track", action="store_true", help="takibi yeniden çalıştırma; aktivite ve video yeniden")
    a = p.parse_args()
    chosen = [c for c in clips() if not a.seqs or c["seq"] in a.seqs]
    if not a.build_only:
        for clip in chosen:
            print("==", clip["seq"], flush=True)
            if not a.no_track:
                track(clip)
            activity(run_dir(clip))
    from cafe.dashboard import build
    build.build_all([run_dir(c) for c in clips() if (run_dir(c) / "activity.csv").exists()])


if __name__ == "__main__":
    main()
