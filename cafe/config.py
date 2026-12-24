"""Bütün ayarlar ve yollar. Yollar repo köküne göredir; başka modül kendi yolunu kurmaz."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Veri (Cafe_Dataset.zip'ten üretilir, git dışı)
DATA_DIR = ROOT / "data" / "cafe_rt" / "sequences"  # çok kameralı sekanslar: kareler, GT, clip_map.csv
CLIPS_DIR = ROOT / "cafe" / "dashboard" / "clips"  # dashboard kliplerinin kareleri

# Elle hazırlananlar (git'te)
SCENES = ROOT / "scenes"  # mekân geometrisi: bölgeler, masalar, kamera modelleri, personel kaydı

# Modeller ve sonuçlar
MODELS = ROOT / "models"
OUT_DIR = ROOT / "outputs"

# Takip ve çok kameralı takip (cafe.core.tracking, cafe.core.multicam)
POSE_MODEL = MODELS / "pose_yolo26s.pt"  # Café'de ince ayarlı; insan olmayan nesneleri bastırır
# ReID yalnız MSMT17 ile eğitilmiştir: Café'de aynı oyuncular bütün mekânlarda yer aldığı için Café ile eğitilmez
REID_MODEL = MODELS / "reid_osnet_ibn_x1_0.pt"  # yerel takip (Deep OC-SORT, Relinker)
XCAM_REID_MODEL = REID_MODEL  # kameralar arası eşleme (aynıysa ikinci kez çalışmaz)
POSTURE_LSTM_MODEL = MODELS / "posture_lstm.pt"  # duruş LSTM'i (oturuyor / ayakta)
DEEPOCSORT = Path(__file__).resolve().parent / "core" / "tracking" / "deepocsort.yaml"  # Relinker kapalı

# Grup aktivitesi (cafe.core.activity)
GROUPNET_MODEL = MODELS / "activity_groupnet.pt"  # kişi başına duruş, grup başına aktivite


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
BATCH_CAMERAS = True  # çok kameralı takipte kameraların pose ve ReID adımı tek toplu geçişte, kare okumayla paralel
KPT_CONF_THR = 0.3
MIN_TRACK_SEC = 0.6  # bundan kısa görülen track çizilmez ve kaydedilmez

# Masa: oranlar kutu yüksekliğine göre
TABLE_MAX_DIST = 0.6  # oturan kişinin kutu merkezi masaya bu kadar yakınsa o masadadır
TABLE_LEAVE_SEC = 1.0  # kutu merkezi bu süre hiçbir masaya yakın değilse masadan kalkmıştır
TABLE_LEAVE_MOVE = 0.5  # Standing iken ayak noktası oturduğu yerden bu kadar uzaklaşırsa kalkmıştır
TABLE_LEAVE_RISE = 0.12  # Standing iken kafa oturduğu andakinden bu kadar yükselirse kalkmıştır
TABLE_EMPTY_SEC = 3.0  # son kişi gittikten sonra masa bu süre daha dolu sayılır

# Sıra ve aktivite: bundan kısa bekleme sayılmaz, masanın sınıfı bundan kısa süre değişmez
QUEUE_MIN_SEC = 9.0
ACT_MIN_SEC = 3.0

# Canlı analiz: yayın gecikmesi (kararlar bu kadar ileriyi görür) ve karar penceresi, saniye
LIVE_LAG_SEC = 10.0
LIVE_WINDOW_SEC = 30.0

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
