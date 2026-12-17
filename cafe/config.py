"""Bütün ayarlar ve yollar. Yollar repo köküne göredir; başka modül kendi yolunu kurmaz."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Veri (Cafe_Dataset.zip'ten üretilir, git dışı)
DATA_DIR = ROOT / "data" / "cafe_rt" / "sequences"  # çok kameralı sekanslar: kareler, GT, clip_map.csv

# Elle hazırlananlar (git'te)
SCENES = ROOT / "scenes"  # mekân geometrisi: bölgeler, masalar, kamera modelleri, personel kaydı

# Modeller ve sonuçlar
MODELS = ROOT / "models"
OUT_DIR = ROOT / "outputs"

# Takip ve çok kameralı takip (cafe.tracking, cafe.multicam)
POSE_MODEL = MODELS / "yolo_26s_pose_ft_nonhuman.pt"  # Café'de ince ayarlı YOLO26s-pose + insan olmayan nesneleri
                                                      # bastıran kişi skoru başı
# ReID: OSNet-IBN, yalnız MSMT17 ile eğitilmiş. Café ile ince ayarlı osnet_x1_0_cafe.pt burada kullanılmıyor: Café'deki
# aktörler bütün mekânlarda (çoğu zaman aynı kıyafetle) çekildiği için mekân ayrımı kişi ayrımı değil (aktör sızıntısı).
REID_MODEL = MODELS / "osnet_ibn_x1_0_msmt17.pt"  # yerel takip (Deep OC-SORT, Relinker)
XCAM_REID_MODEL = REID_MODEL  # kameralar arası eşleme (aynıysa ikinci kez çalışmaz)
POSTURE_LSTM_MODEL = MODELS / "posture_lstm.pt"  # duruş LSTM'i (oturuyor / ayakta)
DEEPOCSORT = Path(__file__).resolve().parent / "tracking" / "deepocsort.yaml"  # Relinker kapalı

# Grup aktivitesi (cafe.activity, cafe/multicam/activity.py)
GROUPNET_MODEL = MODELS / "groupnet.pt"  # kişi başına duruş, grup başına aktivite


def seq_config(seq, name):
    """scenes/<mekân>/<sekans>/<name>.json. Sekans bir mekân klasöründe varsa o; yoksa mekân, sekans adının ilk
    parçasıdır (D_k01 -> D)."""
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
