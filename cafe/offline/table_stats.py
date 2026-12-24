"""Takip çıktısından masa ve kuyruk istatistikleri (stats/).

    python -m cafe.offline.table_stats --run outputs/multicam/E_k01_cam15_cam16
"""
import argparse
from pathlib import Path

from cafe.core.multicam.table_stats import compute


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--min-oturma", type=float, default=5.0, help="saniye; daha kısa oturuşlar sayılmaz")
    p.add_argument("--min-bekleme", type=float, default=3.0,
                   help="saniye; sıra alanından geçip giden kişinin kısa kaydı bekleme sayılmaz")
    a = p.parse_args()
    print(compute(a.run, a.min_oturma, a.min_bekleme))


if __name__ == "__main__":
    main()
