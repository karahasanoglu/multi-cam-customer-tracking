"""Bütün ayarlar ve yollar. Yollar repo köküne göredir; başka modül kendi yolunu kurmaz."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "cafe_rt" / "sequences"
CLIPS_DIR = ROOT / "cafe" / "dashboard" / "clips"

SCENES = ROOT / "scenes"

MODELS = ROOT / "models"
OUT_DIR = ROOT / "outputs"

POSE_MODEL = MODELS / "pose_yolo26s.pt"
REID_MODEL = MODELS / "reid_osnet_ibn_x1_0.pt"
XCAM_REID_MODEL = REID_MODEL
POSTURE_LSTM_MODEL = MODELS / "posture_lstm.pt"
DEEPOCSORT = Path(__file__).resolve().parent / "core" / "tracking" / "deepocsort.yaml"

GAD_MODEL = MODELS / "gad.pt"


def sequence_dir(seq):
    """Kesitin kareleri ve clip_map.csv'si: dashboard klipleri cafe/dashboard/clips altında, öbürleri data altında."""
    folder = CLIPS_DIR / seq
    return folder if folder.is_dir() else DATA_DIR / seq


def seq_config(seq, name):
    """scenes/<mekân>/<sekans>/<name>.json. Sekans bir mekân klasöründe varsa o; yoksa mekân, sekans adının ilk
    parçasıdır (E_k01 -> E)."""
    found = sorted(SCENES.glob(f"*/{seq}"))
    folder = found[0] if found else SCENES / seq.split("_")[0] / seq
    return folder / f"{name}.json"


def zones_path(seq, cam):
    """scenes/<mekân>/<sekans>/camXX/zones.json: kameranın masa, kasa, sıra, personel ve ayna bölgeleri."""
    return seq_config(seq, "zones").parent / f"cam{cam:02d}" / "zones.json"


FPS = 29.97 / 6
IMGSZ = 640
POSE_CONF = 0.1
BATCH_CAMERAS = True
KPT_CONF_THR = 0.3
MIN_TRACK_SEC = 0.6

TABLE_MAX_DIST = 0.6
TABLE_LEAVE_SEC = 1.0
TABLE_LEAVE_MOVE = 0.5
TABLE_LEAVE_RISE = 0.12
TABLE_EMPTY_SEC = 3.0

QUEUE_MIN_SEC = 9.0
ACT_MIN_SEC = 3.0

LIVE_LAG_SEC = 10.0
LIVE_WINDOW_SEC = 30.0

STAFF_MIN_OVERLAP = 0.25
STAFF_MIN_RATIO = 0.8
STAFF_MIN_FRAMES = 10
COUNTER_MIN_OVERLAP = 0.01
COUNTER_BEHIND_MARGIN = 1.5

COLORS = {
    "Sitting": (255, 160, 0),
    "Standing": (0, 200, 0),
    "At table": (0, 140, 255),
    "Personel": (200, 0, 200),
}
ZONE_COLORS = {"table": (0, 176, 255), "counter": (255, 141, 58), "staff": (210, 74, 210), "queue": (63, 185, 122),
               "mirror": (184, 188, 200)}
TABLE_COLORS = {True: (40, 40, 220), False: (60, 170, 60)}
