"""Çok kameralı takip çıktısında grup aktivitesi: activity.csv, activity_stats.json ve activity.mp4.

    python -m cafe.offline.activity --run outputs/multicam/A_s02_cam01_cam02_cam03_cam04_demo
"""
import argparse
import json
from pathlib import Path

from cafe import config
from cafe.core.activity.report import predict, render, stats
from cafe.core.multicam import table_stats


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, type=Path, help="cafe/offline/run.py çıktı klasörü")
    p.add_argument("--groupnet", type=Path, default=config.GROUPNET_MODEL)
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args()
    if not (a.run / "keypoints.npz").exists():
        raise SystemExit(f"{a.run}/keypoints.npz yok: takibi keypoint kaydeden run.py ile yeniden çalıştırın")
    info = json.loads((a.run / "run.json").read_text(encoding="utf-8"))
    table_stats.compute(a.run, min_wait=config.QUEUE_MIN_SEC, name=a.run.name)
    act = predict(a.run, a.groupnet)
    act.to_csv(a.run / "activity.csv", index=False)
    s = stats(act)
    (a.run / "activity_stats.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(s["kisi_saniye"], ensure_ascii=False))
    if not a.no_video:
        render(a.run, act, info)
        print("->", a.run / "activity.mp4")


if __name__ == "__main__":
    main()
