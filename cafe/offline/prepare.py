"""Dashboard kesitlerinin çevrimdışı sonuçları: takip, aktivite, sunum videosu ve dashboard verisi.

    python -m cafe.offline.prepare                 # hepsi
    python -m cafe.offline.prepare --seqs A_s01 C_s03
    python -m cafe.offline.prepare --build-only    # yalnız dashboard verisi
"""
import argparse

from cafe.core.activity import report
from cafe.core.clips import TAG, clips, run_dir
from cafe.core.multicam import tracklet_ids
from cafe.core.results import build
from cafe.offline import run


def track(clip):
    with tracklet_ids.overridden(clip.get("overrides", {})):
        run.run(argparse.Namespace(seq=clip["seq"], cams=clip["cams"], cameras=None, tables=None, videos=None, tag=TAG,
                                   lag=25, online=False, reid=None, xcam_reid=None, pair_model="llr", legacy_ids=False))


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
            report.produce(run_dir(clip))
    build.build_all([run_dir(c) for c in clips() if (run_dir(c) / "activity.csv").exists()])


if __name__ == "__main__":
    main()
