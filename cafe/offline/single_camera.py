"""Tek kamera takibi: poz, ReID, Deep OC-SORT, duruş ve bölgeler.

    python -m cafe.offline.single_camera --seq E_s01 --cam 13
"""
from cafe.core.tracking.common import run
from cafe.core.tracking.step import make_step

if __name__ == "__main__":
    run("pose_tracking_lstm", make_step)
