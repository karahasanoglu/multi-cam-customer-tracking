"""Takip çıktılarından dashboard verisi (outputs/dashboard/clips).

    python -m cafe.offline.build --runs A_s02_cam01_cam02_cam03_cam04_demo
"""
import argparse

from cafe import config
from cafe.core.results.build import build_all, build_one


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", nargs="*", help="outputs/multicam altındaki çıktı adları (varsayılan: aktivitesi olanlar)")
    a = p.parse_args()
    base = config.OUT_DIR / "multicam"
    if a.runs:
        for r in a.runs:
            build_one(base / r)
            print(r, flush=True)
    else:
        build_all(sorted(r for r in base.iterdir() if (r / "activity.csv").exists()))


if __name__ == "__main__":
    main()
