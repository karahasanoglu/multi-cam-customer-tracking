"""Bütün ayarlar ve yollar. Yollar repo köküne göredir; başka modül kendi yolunu kurmaz."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Veri (Cafe_Dataset.zip'ten üretilir, git dışı)
DATA_DIR = ROOT / "data" / "cafe_rt" / "sequences"  # çok kameralı sekanslar: kareler, GT, clip_map.csv
ACTIVITY_DATA = ROOT / "data" / "activity"  # aktivite: pose cache, 5 fps, özellikler, pencereler, tracked
POSTURE_LSTM_DATA = ROOT / "data" / "posture_lstm"
REID_CROPS = ROOT / "data" / "reid_crops"

# Elle hazırlananlar (git'te)
SCENES = ROOT / "scenes"  # mekân geometrisi: bölgeler, masalar, kamera modelleri
ACTIVITY_ZONES = SCENES / "activity" / "annotations.json"  # kamera 5-8 ve 17-20: görüş dönemi başına masa/kasa/kuyruk
ACTIVITY_MIRRORS = SCENES / "activity" / "mirrors.json"
LABELS = ROOT / "labels"
POSTURE_LABELS = LABELS / "posture"  # elle etiketli oturuyor / ayakta kırpıntıları (<set>/samples.csv)
SPLITS = LABELS / "splits"  # aktivite alt kümesi ve train / val / test

# Modeller, eğitim çıktıları, sonuçlar
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
OUT_DIR = ROOT / "outputs"

POSE_MODEL = MODELS / "yolo_26s_pose_ft_nonhuman.pt"  # yolo26s_pose_ft + insan olmayan nesneleri bastıran kişi skoru başı (model.23.cv3)
REID_MODEL = MODELS / "osnet_x1_0_cafe.pt"
POSTURE_LSTM_MODEL = MODELS / "posture_lstm.pt"  # çok kameralı takipteki duruş LSTM'i (eğitim: runs/posture_lstm)
GROUPNET_MODEL = MODELS / "groupnet.pt"  # aktivite modeli (eğitim: runs/activity/group_other_s0)
DEEPOCSORT = Path(__file__).resolve().parent / "tracking" / "deepocsort.yaml"

# Aktivite tanımada kullanılan mekânlar (labels/splits/*.csv "place" sütunu): F = kamera 5-8, diğeri kamera 17-20
PLACES = {"5-8": [5, 6, 7, 8], "17-20": [17, 18, 19, 20]}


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
