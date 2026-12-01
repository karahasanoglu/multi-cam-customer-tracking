from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cafe_rt" / "sequences"
OUT_DIR = ROOT / "outputs"

POSE_MODEL = ROOT / "models" / "yolo26s_pose_ft.pt"
REID_MODEL = ROOT / "models" / "osnet_x1_0_cafe.pt"
POSTURE_LSTM_MODEL = ROOT / "posture_lstm" / "runs" / "lstm_32-16-2" / "best.pt"
DEEPOCSORT = ROOT / "configs" / "deepocsort.yaml"


def seq_config(seq, name):
    """configs/<mekân>/<sekans>/<name>.json. Sekans bir mekân klasöründe varsa o; yoksa mekân, sekans adının ilk
    parçasıdır (E_k01 -> E)."""
    found = sorted((ROOT / "configs").glob(f"*/{seq}"))
    folder = found[0] if found else ROOT / "configs" / seq.split("_")[0] / seq
    return folder / f"{name}.json"

FPS = 29.97 / 6
IMGSZ = 640
POSE_CONF = 0.1
KPT_CONF_THR = 0.3
MIN_TRACK_SEC = 0.6  # bundan kısa görülen track çizilmez ve kaydedilmez

# Masa: oranlar kutu yüksekliğine göre
TABLE_MAX_DIST = 0.6  # oturan kişinin kutu merkezi masaya bu kadar yakınsa o masadadır
TABLE_LEAVE_SEC = 1.0  # kutu merkezi bu süre hiçbir masaya yakın değilse masadan kalkmıştır
TABLE_LEAVE_MOVE = 0.5  # Standing iken ayak noktası oturduğu yerden bu kadar uzaklaşırsa kalkmıştır
TABLE_LEAVE_RISE = 0.12  # Standing iken kafa oturduğu andakinden bu kadar yükselirse kalkmıştır
TABLE_EMPTY_SEC = 3.0  # son kişi gittikten sonra masa bu süre daha dolu sayılır

# Personel: alanlarla örtüşme, alanda kalma oranı ve en az kare sayısı
STAFF_MIN_OVERLAP = 0.25
STAFF_MIN_RATIO = 0.8
STAFF_MIN_FRAMES = 10
COUNTER_MIN_OVERLAP = 0.01
COUNTER_BEHIND_MARGIN = 1.5  # kasa arkasındaki kişinin kutusu ön kenarın en fazla kasa yüksekliğinin bu katı altına iner

# BGR
COLORS = {
    "Sitting": (255, 160, 0),
    "Standing": (0, 200, 0),
    "At table": (0, 140, 255),
    "Personel": (200, 0, 200),
}
ZONE_COLORS = {"table": (0, 176, 255), "counter": (255, 141, 58), "staff": (210, 74, 210), "queue": (63, 185, 122),
               "mirror": (184, 188, 200)}
TABLE_COLORS = {True: (40, 40, 220), False: (60, 170, 60)}
