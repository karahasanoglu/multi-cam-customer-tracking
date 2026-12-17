"""Kesit bittikten sonra ortak kimliklerin yerel iz düzeyinde, bütün kesitin kanıtıyla yeniden belirlenmesi.

Canlı dünya takipçisi (world_tracking) her karede karar verir ve bağları yapışkandır: ilk karelerde kurulan yanlış bir
bağ (örneğin öndeki kişinin iskeletini taşıyan, neredeyse tamamen örtülmüş bir kutu) kesit boyunca kalır ve "bir
kamera ikisini birlikte gösterdi" kuralı doğru birleşmeyi engeller. Burada ise karar bütün kesitin kanıtıyla verilir:

1. Kanıt (Evidence): her karede, farklı kameralardaki her iki yerel iz için 3B uyum (world_tracking.agreement_detail,
   oturan iki görüntü için ortak masa) sonucu; kutu görünürlüğüyle (öndeki kutularca örtülmeyen pay) ağırlıklandırılır,
   çünkü örtülmüş bir kutunun iskeleti öndeki kişiye ait olabilir. Ayrıca her yerel izin temiz (görünürlüğü yüksek,
   sırada olmayan) karelerindeki ReID vektörleri ve gözlem kayıtları (güvenli `evidence.npz` + `evidence_meta.json`,
   geriye dönük `.pkl` okuma destekli) saklanır.
2. Düğümler: yerel izler; sıra düzeltmesi (WorldTracker.relabels), sahne kesmesi (CutDetector) ve kalıcı görünüş
   değişimlerinde (appearance_cuts, takas, devralma) bölünür.
3. Kenarlar: iki düğüm için özellikler (ağırlıklı 3B uyum ve çelişki oranı, temiz ReID kosinüsü, birlikte görülme
   süresi) varsayılan olarak etiketsiz ampirik LLR + EM modeliyle (cafe/multicam/pair_llr.py) aynı kişi olma log-oranına
   çevrilir; karşılaştırma için GT ile öğrenilmiş lojistik model (cafe/multicam/pair_model.json) de desteklenir. Aynı
   kamerada MAX_OVERLAP kareden fazla birlikte görülenler ve 3B çelişenler kesin ayrıdır (cannot-link); aynı kamerada
   yakında devam eden izlere zamansal kenar eklenir.
4. Kümeleme: açgözlü toplamsal kenar daraltma (GAEC; Keuper vd. 2015), yerel arama (refine), engelleyen düğüm taşıma
   (merge_blocked), kanıtsız/kısa parça birleştirme ve kutu tekilleştirme (resolve_duplicates).
"""
import copy
import json
import pickle
from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path

import cv2
import numpy as np

from cafe import config
from cafe.multicam import pair_llr
from cafe.multicam import world_tracking as wt
from cafe.multicam.geometry import box_iou, cosine_two_means, tables_conflict, unit_vector
from cafe.multicam.lens import distort_points

FPS = config.FPS

VIS_CLEAN = .5       # temiz görünüş: kutunun en az bu kadarı öndeki kutularca örtülmemiş
MIN_CLEAN = 3        # temiz ReID ortalaması için en az kare
CLEAN_IOU = .3       # kimlik adımında temiz görünüş: aynı kameradaki başka bir kutuyla IoU en çok bu (None: kapalı).
                     # Önde duran kişinin kutusuna karışan arkadaki kişi (yan yana oturanlar) görünüşü kirletir. D_s01-03
                     # (GT): D_s01 IDF1 .933 -> .955, D_s02 ve D_s03 değişmedi; E_s03 masa 2 takası düzeldi.
OCC_VIS = .35        # örtülü 3B kanıt: çiftin gözlemlerinden birinin görünür payı (visibility) bundan azsa o karenin 3B
OCC_WEIGHT = .5      # uyumu ve çelişkisi OCC_WEIGHT ile çarpılır (OCC_VIS None: kapalı). Öndekinin kutusuna gömülen
                     # arkadaki kişinin üçgenlemesi öndekinin konumunu verir ve onu öndekinin kimliğine bağlar (B_s04
                     # masa 2: cam08'de arkadaki kadın öndeki adamın kimliğini aldı, adamın kendi izi dışlandı).
                     # D_s01-03 (GT): IDF1 aynı, D_s01 idsw 25 -> 26; B_s04 düzeldi; E_s02/E_s03 değişim azaldı.
NO_EVIDENCE_CAP = False  # hiç 3B uyumu (bir kareden az) ve temiz görünüşü olmayan çiftin pozitif ağırlığı 0'a indirilir
                     # (B_s05 cam8 örtülü kişi herkese +0,9 alıyordu). Kapalı: D_s01 IDF1 .955 -> .912.
MIN_TOGETHER = 3    # iki düğüm arasında kenar için en az birlikte görülme karesi
MAX_OVERLAP = 2      # aynı kamerada bundan çok kare birlikte görülen iki düğüm aynı kişi olamaz
MISSING_COS = .65   # temiz ReID ortalaması olmayan çiftin kosinüs değeri (no_cos özelliğiyle birlikte)
FEATURES = ("agree", "contradict", "cos", "no_cos", "log_together")
CUT_DIFF = 10.0      # sahne kesmesi: 64x36 gri karelerin ortalama mutlak farkı bütün kameralarda bunun üstünde
                     # (D kesitlerinde kesme dışında kameraların en küçüğü en çok 5,7; D_r05 kesmesinde 14,1)
APPEARANCE_COS = .65 # iz içi görünüş değişimi: kare, son karelerin ortalamasına bundan az benziyorsa bölünür (OSNet-IBN)
APPEARANCE_WINDOW = 8
SWAP_COS = .8       # takas: başka bir izin kesmesine yakın, görünüşü bunun altına düşen iz de bölünür (None: kapalı)
SWAP_WINDOW = 3
TAKEOVER_COS = .7    # devralma: süren izin bitişten sonraki görünüşü biten ize en az bu kadar benziyor (None: kapalı)
TAKEOVER_FRAMES = 10  # karşılaştırılan temiz kare sayısı (her yanda)
TAKEOVER_SPAN = 40   # bitişin iki yanında bakılan kare aralığı
PERSIST_COS = .8    # görünüş değişiminden önceki ve sonraki temiz karelerin benzerliği bunun altındaysa kalıcı
PERSIST_FRAMES = 10
PERSIST_UNVERIFIED = True  # iki yanda yeterli temiz kare yoksa (çoğunlukla örtülü iz) kesme yine de yapılsın mı
PERSIST_GAP = 3
BORDER_PX = 4       # ham kutu görüntü kenarına bu kadar yakınsa kişi kadraj dışına taşıyor
BORDER_UNSURE = True  # kenara değen kutunun 3B çelişkisi sayılmaz (iskeleti eksik, kenarda lens hatası büyük)
AMBIGUITY_SHARE = True  # belirsiz uyum atılmaz, uyduğu kişi sayısının AMBIGUITY_POWER kuvvetine bölünerek sayılır
AMBIGUITY_POWER = 2.0
AMBIGUITY = True    # bir gözlemin öbür kamerada birden çok kişiyle uyduğu karelerde uyum 1/k^p (ya da 0) sayılır
CONTINUITY = 2.0  # görünüş kesmesiyle ayrılan ardışık parçalar arası kenar ağırlığı (log-oran)
BLIND_INFO = .15     # çiftlerinin hiçbirinde bu kadar 3B kanıt ve temiz ReID olmayan parça komşu parçasına döner (None: kapalı)
MERGE_ROUNDS = 20    # engelleyen düğümleri taşıyarak küme birleştirme turları (0: kapalı)
MERGE_BLOCKERS = 2   # bir birleştirmede en çok bu kadar yerel izin engelleyen parçaları taşınır
BLIND_MIN_TOGETHER = True   # kanıt sayılan çift en az MIN_TOGETHER kare birlikte görülmüş olmalı
RETURN_COS = .8       # dönüş: bütün kameralarda biten kimlik ile sonra başlayan kimlik, en az RETURN_CAMS ortak kamerada
RETURN_GAP = 60.0     # medyan görünüş kosinüsü bu kadarsa ve ara RETURN_GAP sn'den kısaysa birleşir (C_s02 masa 3 kadını;
RETURN_CAMS = 2       # TEMP_GAP'i uzatmak B_s04'ü bozuyordu). None: kapalı
STAFF_SEP = .8        # personel ayrımı: kutularının en az bu payı personel bölgesinde ya da kasa arkasında olan iz parçası,
STAFF_SEATED = .5     # kutularının en az STAFF_SEATED payında masada oturan parçayla aynı kişi olamaz (A_s01: cam2 kasiyeri
                      # alt kenarda kesik, geometri vetosu düşüyor ve benzer hırkalı oturan müşteriyle birleşiyordu). None: kapalı
RELABEL_SOFT = True  # C_s01 cam10 mavi hırkalı kadın: sıradan çıkarken iz kesilip dönüşte yeni kimlik alıyordu; D/B/E değişmedi. sıra çıkışı düzeltmesinin (relabel) kestiği yerel iz sınırı aşılabilir (CONTINUITY kenarı) sayılır
BLIND_TRACK = True    # bütün parçaları kanıtsız olan yerel iz tek parça sayılır: parçalar en uzun parçanın kümesine döner
                     # (B_s05 cam8: masa arkasında tamamen örtülü kişinin izi rastgele kümelere dağılıyordu). BLIND_INFO
                     # .1 -> .15 ve BLIND_MIN_TOGETHER ile birlikte: D_s01-03 IDF1 aynı (idsw 26/16/14 -> 24/18/14),
                     # B_s05 kimlik değişimi 9 -> 5, E_s02/E_s03 20/17 -> 19/18.
BLIND_EXCLUDE = False # kanıtsız düğümler kümelemeye girmez, sonra izlerine döner ya da en uyumlu kümeye katılır
REFINE_ROUNDS = 20 # GAEC sonrası düğüm taşıma turları (0: kapalı)
SWAP_TAILS = 10      # kuyruk takası: iki kümenin T anından sonraki parçaları yer değiştirince toplam ağırlık artıyorsa
                     # değiştirilir; T, iki kümede de bu kadar kare içinde başlayan bir parçanın başı (None: kapalı).
                     # Yan yana oturan iki kişi birlikte kalkınca ikisinin de izi aynı anda bölünür; açgözlü
                     # birleştirme sonraki parçaları çapraz bağlayabilir ve tek düğüm taşıma bunu düzeltemez. B_s04
                     # (41 sn ekose / siyah ceket) düzeldi; D_s01-03 (GT), E_s02, E_s03 değişmedi.
ATTACH_FRAMES = 15  # bundan kısa, kümelemede yalnız kalan düğüm birkaç karelik kanıtla en uyumlu kümeye katılır
ATTACH_MIN = 0.0    # katılmak için kümeye en az bu kadar toplam log-oran (etiketsiz LLR ölçeğinde; 1,0 iken D_r01-05
                    # bir-iki saniyelik kimlik 12, 0 iken 6; D_s IDF1 değişmez)
ABSORB_FRAMES = 15  # kümelemede yalnız kalan, bölünmüş izin bu kadar ya da daha kısa parçası komşu parçaya katılır
# Sert kısıtlar ve zamansal kenarlar. Zaman saniye, uzaklık metre.
XCAM_CANNOT_ERR = .35  # kameralar arası cannot-link: eş-görünür karelerdeki medyan üçgenleme hatası (kutu boyu) bundan
                       # büyük (D_s01-03, .25 ile: 3188 farklı kişi çifti, 2 aynı kişi). B/C/E kalibrasyonu daha gevşek:
                       # oralardaki çıktılar .35 ile üretildi; None: kapalı
XCAM_CANNOT_MIN = 5    # bunun için en az geçerli eş-görünür kare (tek gürültülü kare veto etmez)
XCAM_CANNOT_MAD = 4.0  # kamera çifti başına sınır en az: güçlü eşlerin hata medyanı + bu kadar MAD
VEL_MAX = None         # hız cannot-link'i: ardışık iki düğüm arasında gereken hız bundan büyük (None: kapalı). 5 m/s
                       # ile D_s01-03'te kimlik değişimi 52 -> 60: tek görüş uç konumları bu sınır için fazla gürültülü
VEL_SLACK = .5         # konum payı; uçlardan biri üçgenlenmemişse +.5
VEL_WINDOW = 3.0       # yalnız bu kadar saniye arayla biten / başlayan düğümler
TEMPORAL = True        # aynı kamerada biten ve başlayan düğümler arası zamansal kenarlar (çevrimdışı Relinker)
TEMP_GAP = 10.0        # en uzun ara
TEMP_SPEED, TEMP_SLACK = 1.5, .7   # erişilebilir uzaklık = hız x ara + pay
TEMP_BIAS, TEMP_POS = .5, 1.0      # ağırlık = TEMP_BIAS - TEMP_POS x uzaklık / erişim + görünüş log-oranı; yalnız olumlu
                                   # kenarlar alınır. D_s01-03'te IDF1 -1..1 arasında aynı; .5, D_r01-05'te kimlik
                                   # sayısını 82 -> 67 indirir (hayalet bağ ve mekânsal kopukluk 0)
TEMP_K = 3             # her düğüm ucu için en iyi bu kadar aday
TEMP_END = 5           # uç konumu ve görünüşü için kare
DEDUP = True           # son kontrol: aynı kamera ve karede aynı kimlik kalmaz
NO_ID = 0              # kimliksiz kutu (tracks.csv'de boş global_id)
# Görünüş temsili
APP_CAM_NORM = False   # kamera-dengeli normalizasyon: kesitin bütün gözlemlerinden kamera ortalaması çıkarılır, boyut
                       # başına (shrinkage) ölçeklenir
APP_SHRINK = .5        # ölçek: (1 - λ) x boyutun std'si + λ x ortalama std
APP_PROTOS = 1         # düğüm başına görünüş prototipi (2: temiz kareler iki öbeğe ayrılır, çift benzerliği en iyi
                       # prototip çifti; ön / arka görünüş)
SOLVER = "gaec"        # ilk kümeleme: "gaec" (açgözlü + yerel arama); "bound": ayrıca LP üst sınırı (tanı); "exact":
                       # cutting-plane MILP (D_s03'te 30 dakikada bitmedi; yalnız küçük graflar için)
EXACT_TIME = 60.0      # "exact": tur başına MILP süre sınırı (sn)
EXACT_ROUNDS = 40      # "exact": en çok kesme düzlemi turu
MODEL_PATH = Path(__file__).with_name("pair_model.json")


@dataclass(frozen=True)
class ClusterConfig:
    """Immutable configuration bundle for offline tracklet clustering (eliminates global mutation)."""
    fps: float = FPS
    vis_clean: float = VIS_CLEAN
    min_clean: int = MIN_CLEAN
    clean_iou: float | None = CLEAN_IOU
    occ_vis: float | None = OCC_VIS
    occ_weight: float = OCC_WEIGHT
    min_together: int = MIN_TOGETHER
    no_evidence_cap: bool = NO_EVIDENCE_CAP
    max_overlap: int = MAX_OVERLAP
    missing_cos: float = MISSING_COS
    cut_diff: float = CUT_DIFF
    appearance_cos: float = APPEARANCE_COS
    appearance_window: int = APPEARANCE_WINDOW
    swap_cos: float | None = SWAP_COS
    swap_window: int = SWAP_WINDOW
    takeover_cos: float | None = TAKEOVER_COS
    takeover_frames: int = TAKEOVER_FRAMES
    takeover_span: int = TAKEOVER_SPAN
    persist_cos: float | None = PERSIST_COS
    persist_frames: int = PERSIST_FRAMES
    persist_unverified: bool = PERSIST_UNVERIFIED
    persist_gap: int = PERSIST_GAP
    border_px: int = BORDER_PX
    border_unsure: bool = BORDER_UNSURE
    ambiguity_share: bool = AMBIGUITY_SHARE
    ambiguity_power: float = AMBIGUITY_POWER
    ambiguity: bool = AMBIGUITY
    continuity: float = CONTINUITY
    blind_info: float | None = BLIND_INFO
    merge_rounds: int = MERGE_ROUNDS
    merge_blockers: int = MERGE_BLOCKERS
    blind_exclude: bool = BLIND_EXCLUDE
    blind_track: bool = BLIND_TRACK
    relabel_soft: bool = RELABEL_SOFT
    return_cos: float | None = RETURN_COS
    return_gap: float = RETURN_GAP
    return_cams: int = RETURN_CAMS
    staff_sep: float | None = STAFF_SEP
    staff_seated: float = STAFF_SEATED
    blind_min_together: bool = BLIND_MIN_TOGETHER
    refine_rounds: int = REFINE_ROUNDS
    swap_tails: int | None = SWAP_TAILS
    attach_frames: int = ATTACH_FRAMES
    attach_min: float = ATTACH_MIN
    absorb_frames: int = ABSORB_FRAMES
    xcam_cannot_err: float | None = XCAM_CANNOT_ERR
    xcam_cannot_min: int = XCAM_CANNOT_MIN
    xcam_cannot_mad: float = XCAM_CANNOT_MAD
    vel_max: float | None = VEL_MAX
    vel_slack: float = VEL_SLACK
    vel_window: float = VEL_WINDOW
    temporal: bool = TEMPORAL
    temp_gap: float = TEMP_GAP
    temp_speed: float = TEMP_SPEED
    temp_slack: float = TEMP_SLACK
    temp_bias: float = TEMP_BIAS
    temp_pos: float = TEMP_POS
    temp_k: int = TEMP_K
    temp_end: int = TEMP_END
    dedup: bool = DEDUP
    app_cam_norm: bool = APP_CAM_NORM
    app_shrink: float = APP_SHRINK
    app_protos: int = APP_PROTOS
    solver: str = SOLVER
    exact_time: float = EXACT_TIME
    exact_rounds: int = EXACT_ROUNDS
    llr: pair_llr.LlrConfig = field(default_factory=pair_llr.LlrConfig.from_globals)

    @classmethod
    def from_globals(cls):
        return cls(
            fps=FPS, vis_clean=VIS_CLEAN, min_clean=MIN_CLEAN, clean_iou=CLEAN_IOU, occ_vis=OCC_VIS, occ_weight=OCC_WEIGHT,
            min_together=MIN_TOGETHER, no_evidence_cap=NO_EVIDENCE_CAP,
            max_overlap=MAX_OVERLAP, missing_cos=MISSING_COS, cut_diff=CUT_DIFF,
            appearance_cos=APPEARANCE_COS, appearance_window=APPEARANCE_WINDOW,
            swap_cos=SWAP_COS, swap_window=SWAP_WINDOW, takeover_cos=TAKEOVER_COS,
            takeover_frames=TAKEOVER_FRAMES, takeover_span=TAKEOVER_SPAN,
            persist_cos=PERSIST_COS, persist_frames=PERSIST_FRAMES,
            persist_unverified=PERSIST_UNVERIFIED, persist_gap=PERSIST_GAP,
            border_px=BORDER_PX, border_unsure=BORDER_UNSURE,
            ambiguity_share=AMBIGUITY_SHARE, ambiguity_power=AMBIGUITY_POWER, ambiguity=AMBIGUITY,
            continuity=CONTINUITY, blind_info=BLIND_INFO,
            merge_rounds=MERGE_ROUNDS, merge_blockers=MERGE_BLOCKERS, blind_exclude=BLIND_EXCLUDE, blind_track=BLIND_TRACK, relabel_soft=RELABEL_SOFT, return_cos=RETURN_COS, return_gap=RETURN_GAP, return_cams=RETURN_CAMS, staff_sep=STAFF_SEP, staff_seated=STAFF_SEATED, blind_min_together=BLIND_MIN_TOGETHER,
            refine_rounds=REFINE_ROUNDS, swap_tails=SWAP_TAILS, attach_frames=ATTACH_FRAMES, attach_min=ATTACH_MIN,
            absorb_frames=ABSORB_FRAMES, xcam_cannot_err=XCAM_CANNOT_ERR,
            xcam_cannot_min=XCAM_CANNOT_MIN, xcam_cannot_mad=XCAM_CANNOT_MAD,
            vel_max=VEL_MAX, vel_slack=VEL_SLACK, vel_window=VEL_WINDOW,
            temporal=TEMPORAL, temp_gap=TEMP_GAP, temp_speed=TEMP_SPEED, temp_slack=TEMP_SLACK,
            temp_bias=TEMP_BIAS, temp_pos=TEMP_POS, temp_k=TEMP_K, temp_end=TEMP_END,
            dedup=DEDUP, app_cam_norm=APP_CAM_NORM, app_shrink=APP_SHRINK, app_protos=APP_PROTOS,
            solver=SOLVER, exact_time=EXACT_TIME, exact_rounds=EXACT_ROUNDS,
            llr=pair_llr.LlrConfig.from_globals(),
        )

    def to_dict(self):
        return asdict(self)


def build_adjacency(weights):
    adj = defaultdict(dict)
    for (a, b), v in weights.items():
        adj[a][b] = adj[a].get(b, 0.0) + v
        adj[b][a] = adj[b].get(a, 0.0) + v
    return adj


def build_banned(cannot):
    banned = defaultdict(set)
    for a, b in cannot:
        banned[a].add(b)
        banned[b].add(a)
    return banned


def group_track_pieces(frames):
    pieces = defaultdict(list)
    for n in frames:
        pieces[n[:2]].append(n)
    return pieces


def unit_mean(vectors):
    return unit_vector(np.mean(np.asarray(vectors, np.float32), axis=0))


def at_border(box, size, margin=BORDER_PX):
    """Ham (lens düzeltmesi öncesi) kutu görüntü kenarına değiyor mu: kişinin bir kısmı görüntü dışında."""
    x1, y1, x2, y2 = box[:4]
    return bool(x1 <= margin or y1 <= margin or x2 >= size[0] - margin or y2 >= size[1] - margin)


def visibility(boxes, size=(1920, 1080), scale=8):
    """Her kutunun, kameraya daha yakın (alt kenarı daha aşağıda) kutularca örtülmeyen alan payı. size: (genişlik,
    yükseklik)."""
    out = np.ones(len(boxes))
    if len(boxes) < 2:
        return out
    cover = np.zeros((int(size[1]) // scale + 1, int(size[0]) // scale + 1), bool)
    for i in np.argsort([-b[3] for b in boxes]):
        x1, y1, x2, y2 = (int(round(v / scale)) for v in boxes[i])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(cover.shape[1], x2), min(cover.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            continue
        out[i] = 1 - cover[y1:y2, x1:x2].mean()
        cover[y1:y2, x1:x2] = True
    return out


class CutDetector:
    """Bütün kameralarda aynı anda görüntü tamamen değişirse sahne kesmesi. Tek kameradaki büyük değişim (kameranın
    önünden geçen biri) sayılmaz."""

    def __init__(self, cut_diff=None):
        self.prev = None
        self.cut_diff = cut_diff

    def update(self, images):
        small = [cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
                 for i in images]
        thr = CUT_DIFF if self.cut_diff is None else self.cut_diff
        cut = self.prev is not None and min(float(np.abs(a - b).mean()) for a, b in zip(small, self.prev)) > thr
        self.prev = small
        return cut


# Kanıt satırları (kameralar arası gözlem çifti başına) ve gözlem kayıtlarının sütunları.
ROW_COLS = ("frame", "cam_a", "local_a", "cam_b", "local_b", "result", "weight", "border",
            "error", "x", "y", "height")   # error: normalize reprojeksiyon hatası (kutu boyu); x, y: üçgenlenen zemin
OBS_COLS = ("frame", "cam", "local", "x1", "y1", "x2", "y2", "cut", "vis", "iou", "near", "fx", "fy", "feet",
            "posture", "table", "queue")   # iou: aynı kameradaki en büyük IoU; near: en yakın kutu merkezi / kutu
                                           # genişliği; fx, fy: tek görüş zemin konumu; feet: konum ayaktan;
                                           # posture: 1 oturuyor, 0 ayakta; table: ortak masa (-1 yok)


class RowCol(IntEnum):
    FRAME = 0
    CAM_A = 1
    LOCAL_A = 2
    CAM_B = 3
    LOCAL_B = 4
    RESULT = 5
    WEIGHT = 6
    BORDER = 7
    ERROR = 8
    X = 9
    Y = 10
    HEIGHT = 11


class ObsCol(IntEnum):
    FRAME = 0
    CAM = 1
    LOCAL = 2
    X1 = 3
    Y1 = 4
    X2 = 5
    Y2 = 6
    CUT = 7
    VIS = 8
    IOU = 9
    NEAR = 10
    FX = 11
    FY = 12
    FEET = 13
    POSTURE = 14
    TABLE = 15
    QUEUE = 16


def _proximity(boxes):
    """Her kutu için aynı kameradaki öbür kutularla en büyük IoU ve en yakın merkez uzaklığı (kendi genişliğine göre)."""
    n = len(boxes)
    iou, near = np.zeros(n), np.full(n, np.inf)
    for i in range(n):
        bi = boxes[i]
        w = max(bi[2] - bi[0], 1.0)
        ci = np.array([(bi[0] + bi[2]) / 2, (bi[1] + bi[3]) / 2])
        for j in range(n):
            if i == j:
                continue
            bj = boxes[j]
            iou[i] = max(iou[i], box_iou(bi, bj))
            near[i] = min(near[i], float(np.linalg.norm(ci - [(bj[0] + bj[2]) / 2, (bj[1] + bj[3]) / 2])) / w)
    return iou, near


def _meta_path_for(npz_path):
    p = Path(npz_path)
    return p.with_name(f"{p.stem}_meta.json")


class Evidence:
    """Kesit boyunca kare kare toplanan çift kanıtı, temiz görünüşler ve gözlem kayıtları."""

    def __init__(self, cams, projections, sizes=None, lens=None):
        """sizes: {kamera: (genişlik, yükseklik)}; lens: {kamera: k} (verilmezse 0.0)."""
        self.cams = list(cams)
        self.P = {c: np.asarray(projections[c], float) for c in self.cams if c in projections}
        self.sizes = {c: tuple((sizes or {}).get(c, (1920, 1080))) for c in self.cams}
        self.lens = {c: float((lens or {}).get(c, 0.0)) for c in self.cams}
        self.drift = defaultdict(list)     # (kamera, yerel id) -> [(kare, son kareler ortalamasına kosinüs)]
        self._recent = defaultdict(lambda: deque(maxlen=APPEARANCE_WINDOW))
        self.frames = defaultdict(list)    # (kamera, yerel id) -> kareler
        self.clean = defaultdict(list)     # (kamera, yerel id) -> [(kare, ReID vektörü)]
        self.rows = []                     # kare başına dizi, sütunlar ROW_COLS
        self._obs_base = None              # yüklenmiş (obs, kpts, emb) dizileri (varsa)
        self._obs, self._kpts, self._emb = [], [], []   # yeni gözlem başına OBS_COLS, 17x3 keypoint, ReID vektörü
        self._obs_cache = None

    def add(self, frame, groups, queue=None):
        """groups: {kamera: [Observation]}; queue: {kamera: sıradaki yerel id'ler}."""
        self._obs_cache = None
        views = []
        for c in self.cams:
            obs = groups.get(c, [])
            boxes = [o.box for o in obs]
            iou, near = _proximity(boxes)
            for o, v, ov, nr in zip(obs, visibility(boxes, self.sizes[c]), iou, near):
                key = (c, int(o.local_id))
                self.frames[key].append(frame)
                emb, recent = unit_vector(np.asarray(o.embedding, np.float32)), self._recent[key]
                if recent:
                    self.drift[key].append((frame, float(emb @ unit_vector(np.mean(recent, axis=0)))))
                recent.append(emb)
                queued = o.local_id in (queue or {}).get(c, ())
                if v > VIS_CLEAN and not queued:
                    self.clean[key].append((frame, np.asarray(o.embedding, np.float16)))
                views.append((c, o, float(v)))
                xy, gate = wt.single_view(o, self.P[c])
                posture = 1 if o.posture == "Sitting" else 0 if o.posture == "Standing" else -1
                self._obs.append((frame, c, o.local_id, *o.box[:4], float(getattr(o, "cut", False)), v, ov, nr,
                                  *(xy if xy is not None else (np.nan, np.nan)),
                                  float(gate == wt.SETTINGS["feet_distance"]), posture,
                                  -1 if o.shared_table is None else o.shared_table, float(queued)))
                kp = np.zeros((17, 3)) if o.keypoints is None else np.asarray(o.keypoints, float)
                self._kpts.append(kp.astype(np.float16))
                self._emb.append(np.asarray(o.embedding, np.float16))
        out = []
        pairs = [(ca, oa, va, cb, ob, vb) for i, (ca, oa, va) in enumerate(views) for cb, ob, vb in views[i + 1:]
                 if ca != cb]
        details = wt.agreement_details([(oa, self.P[ca], ob, self.P[cb]) for ca, oa, _, cb, ob, _ in pairs])
        for (ca, oa, va, cb, ob, vb), (r, error, xy, height) in zip(pairs, details):
            geo = (error, *(xy if xy is not None else (np.nan, np.nan)), np.nan if height is None else height)
            # Eksik masa (personel, masa bölgesi dışında) bilinmiyor demektir, çelişki değil.
            border = int(getattr(oa, "cut", False) or getattr(ob, "cut", False))
            if tables_conflict(oa, ob):
                # Kenarda kesik kutunun masası güvenilmez (merkezi yukarı kayar, yeni iz komşu masaya atanır): geometri
                # uyuşuyorsa masa çelişkisi kenar işaretini taşır, BORDER_UNSURE açıkken sayılmaz (B_s05 cam5 bej
                # kazaklı adam). Geometri de uyuşmuyorsa masa çelişkisi sayılır (B_s04'te gerekli).
                result, border = -1, int(bool(border) and bool(r))
            else:
                result = -1 if r is False else 0 if r is None else 1
            out.append((frame, ca, oa.local_id, cb, ob.local_id, result, va * vb, border, *geo))
        if out:
            self.rows.append(np.array(out, float))

    def observations(self):
        """Gözlem kayıtları: (OBS_COLS dizisi, keypoint'ler (N, 17, 3), ReID vektörleri (N, D))."""
        if self._obs_cache is not None:
            return self._obs_cache
        parts = []
        if self._obs_base is not None and len(self._obs_base[0]) > 0:
            parts.append(self._obs_base)
        if len(self._obs) > 0:
            parts.append((np.array(self._obs, float), np.stack(self._kpts), np.stack(self._emb)))
        if not parts:
            res = (np.zeros((0, len(OBS_COLS))), np.zeros((0, 17, 3), np.float16), np.zeros((0, 0), np.float16))
        elif len(parts) == 1:
            res = parts[0]
        else:
            res = (np.concatenate([p[0] for p in parts]),
                   np.concatenate([p[1] for p in parts]),
                   np.concatenate([p[2] for p in parts]))
        self._obs_cache = res
        return res

    def all_rows(self):
        return np.concatenate(self.rows) if self.rows else np.zeros((0, len(ROW_COLS)))

    def visible_cameras(self, xy, z=1.0):
        """(x, y, z) 3B noktasının ham sensör içinde göründüğü kamera sayısı (lens bozulması dahil)."""
        n = 0
        pt = np.array([xy[0], xy[1], z, 1.0], float)
        for c, P in self.P.items():
            q = P @ pt
            if q[2] <= 0:
                continue
            uv = q[:2] / q[2]
            w, h = self.sizes.get(c, (1920, 1080))
            k = float(self.lens.get(c, 0.0))
            if k != 0.0:
                uv = distort_points(uv[None], k, (w, h))[0]
            n += int(0 <= uv[0] < w and 0 <= uv[1] < h)
        return n

    def same_person_keypoints(self, rows, relabels=(), scene_cuts=(),
                              keypoints=wt.SETTINGS["keypoints"],
                              conf_thr=wt.SETTINGS["keypoint_confidence"], cfg=None):
        """GT'siz kendiliğinden etiketli aynı kişi çiftlerinin eklem noktası eşlemeleri.
        Dönüş: ([(cam_a, cam_b, frame, pt_a, pt_b)], aynı_kişi_çift_sayısı)."""
        obs, kpts, _ = self.observations()
        if not len(obs) or not self.P:
            return [], 0
        cfg = ClusterConfig.from_globals() if cfg is None else cfg
        tracks = set(self.frames) | set(zip(rows.camera, rows.local_id))
        cuts = node_cuts(self, relabels, scene_cuts, tracks, cfg)
        feats, frames = pair_features(self, cuts, cfg)
        strong, geo1, *_ = pair_llr.self_labels(feats, cannot_links(frames, cfg), cfg.llr)
        same = strong | geo1
        node = node_of(cuts)
        by_node = defaultdict(dict)
        for i, o in enumerate(obs):
            by_node[node(int(o[ObsCol.CAM]), int(o[ObsCol.LOCAL]), int(o[ObsCol.FRAME]))][int(o[ObsCol.FRAME])] = i
        points = []
        for a, b in same:
            for f in set(by_node[a]) & set(by_node[b]):
                ka, kb = kpts[by_node[a][f]].astype(float), kpts[by_node[b][f]].astype(float)
                for k in keypoints:
                    if ka[k, 2] >= conf_thr and kb[k, 2] >= conf_thr:
                        points.append((a[0], b[0], int(f), ka[k, :2], kb[k, :2]))
        return points, len(same)

    @staticmethod
    def evidence_path(run_dir):
        """Çıktı klasöründeki kanıt dosyası: önce güvenli evidence.npz, yoksa eski evidence.pkl."""
        run_dir = Path(run_dir)
        npz = run_dir / "evidence.npz"
        if npz.is_file():
            return npz
        pkl = run_dir / "evidence.pkl"
        return pkl if pkl.is_file() else None

    @classmethod
    def load_run(cls, run_dir):
        """Çıktı klasöründen kanıtı yükler (önce evidence.npz, yoksa geriye dönük evidence.pkl)."""
        path = cls.evidence_path(run_dir)
        if path is None:
            raise FileNotFoundError(f"{run_dir}: evidence.npz veya evidence.pkl bulunamadı")
        return cls.load(path)

    def save(self, path):
        """Kanıtı kaydeder. Varsayılan güvenli biçim: evidence.npz (allow_pickle=False) + evidence_meta.json.
        Açıkça .pkl uzantısı verilirse eski pickle biçimiyle yazar."""
        path = Path(path)
        obs, kpts, emb = self.observations()
        rows = self.all_rows()
        if path.suffix == ".pkl":
            with open(path, "wb") as f:
                pickle.dump(dict(version=2, cams=self.cams, P=self.P, sizes=self.sizes, lens=self.lens,
                                 frames=dict(self.frames), clean=dict(self.clean), drift=dict(self.drift),
                                 rows=rows, obs=obs, kpts=kpts, emb=emb), f)
            return path
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        frames_index, frames_vals = [], []
        for (c, l), fs in sorted(self.frames.items()):
            frames_index.append([int(c), int(l), len(fs)])
            frames_vals.extend(int(f) for f in fs)
        clean_index, clean_fs, clean_embs = [], [], []
        for (c, l), items in sorted(self.clean.items()):
            clean_index.append([int(c), int(l), len(items)])
            for f, e in items:
                clean_fs.append(int(f))
                clean_embs.append(np.asarray(e, np.float16))
        drift_index, drift_fs, drift_vals = [], [], []
        for (c, l), items in sorted(self.drift.items()):
            drift_index.append([int(c), int(l), len(items)])
            for f, cos in items:
                drift_fs.append(int(f))
                drift_vals.append(float(cos))
        p_cams = sorted(self.P)
        p_mats = np.stack([self.P[c] for c in p_cams]) if p_cams else np.zeros((0, 3, 4), float)
        clean_emb_arr = np.stack(clean_embs) if clean_embs else np.zeros((0, 0), np.float16)
        meta = dict(
            version=3,
            cams=[int(c) for c in self.cams],
            sizes={str(int(c)): list(v) for c, v in self.sizes.items()},
            lens={str(int(c)): float(v) for c, v in self.lens.items()},
            frames_index=frames_index,
            clean_index=clean_index,
            drift_index=drift_index,
        )
        np.savez_compressed(
            path,
            rows=rows,
            obs=obs,
            kpts=kpts,
            emb=emb,
            p_cams=np.array(p_cams, dtype=np.int64),
            p_mats=p_mats,
            frames_flat=np.array(frames_vals, dtype=np.int64),
            clean_frames=np.array(clean_fs, dtype=np.int64),
            clean_emb=clean_emb_arr,
            drift_frames=np.array(drift_fs, dtype=np.int64),
            drift_cos=np.array(drift_vals, dtype=np.float32),
        )
        _meta_path_for(path).write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return path

    @classmethod
    def _from_parts(cls, cams, P, sizes, lens, frames, clean, drift, rows, obs, kpts, emb):
        ev = cls(cams, P, sizes=sizes, lens=lens)
        ev.frames = defaultdict(list, frames)
        ev.clean = defaultdict(list, clean)
        ev.drift = defaultdict(list, drift)
        if rows.shape[1] == 7:   # kenar sütunu olmayan eski kanıt
            rows = np.column_stack([rows, np.zeros(len(rows))])
        if rows.shape[1] < len(ROW_COLS):   # sürekli geometrisi olmayan eski kanıt
            rows = np.column_stack([rows, np.full((len(rows), len(ROW_COLS) - rows.shape[1]), np.nan)])
        ev.rows = [rows] if len(rows) else []
        ev._obs_base = (obs, kpts, emb)
        return ev

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_dir():
            return cls.load_run(path)
        if path.suffix == ".npz":
            meta = json.loads(_meta_path_for(path).read_text(encoding="utf-8"))
            with np.load(path, allow_pickle=False) as z:
                p_cams = z["p_cams"].tolist()
                p_mats = z["p_mats"]
                P = {int(c): np.asarray(p_mats[i], float) for i, c in enumerate(p_cams)}
                frames, pos = {}, 0
                ff = z["frames_flat"].tolist()
                for c, l, n in meta["frames_index"]:
                    frames[(int(c), int(l))] = ff[pos:pos + n]
                    pos += n
                clean, pos = {}, 0
                cf, ce = z["clean_frames"].tolist(), z["clean_emb"]
                for c, l, n in meta["clean_index"]:
                    clean[(int(c), int(l))] = [(cf[pos + i], ce[pos + i]) for i in range(n)]
                    pos += n
                drift, pos = {}, 0
                df, dv = z["drift_frames"].tolist(), z["drift_cos"].tolist()
                for c, l, n in meta["drift_index"]:
                    drift[(int(c), int(l))] = [(df[pos + i], dv[pos + i]) for i in range(n)]
                    pos += n
                rows = np.asarray(z["rows"], float)
                obs = np.asarray(z["obs"], float)
                kpts = np.asarray(z["kpts"], np.float16)
                emb = np.asarray(z["emb"], np.float16)
            cams = [int(c) for c in meta["cams"]]
            sizes = {int(c): tuple(v) for c, v in meta.get("sizes", {}).items()}
            lens = {int(c): float(v) for c, v in meta.get("lens", {}).items()}
            return cls._from_parts(cams, P, sizes, lens, frames, clean, drift, rows, obs, kpts, emb)

        with open(path, "rb") as f:
            d = pickle.load(f)
        cams = list(d["cams"])
        P = d.get("P", {})
        sizes = d.get("sizes", {})
        lens = d.get("lens", {})
        rows = np.asarray(d["rows"], float)
        obs = d.get("obs", np.zeros((0, len(OBS_COLS))))
        kpts = d.get("kpts", np.zeros((0, 17, 3), np.float16))
        emb = d.get("emb", np.zeros((0, 0), np.float16))
        return cls._from_parts(cams, P, sizes, lens, d["frames"], d["clean"], d.get("drift", {}),
                               rows, obs, kpts, emb)


def cuts_from_relabels(relabels, scene_cuts=(), tracks=()):
    """{(kamera, yerel id): yeni bölümün başladığı kareler}: sıra düzeltmesi olan izler kişi sıradan çıktığında,
    tracks içindeki bütün izler sahne kesmelerinde bölünür."""
    cuts = defaultdict(set)
    for r in relabels:
        cuts[(int(r["camera"]), int(r["local_id"]))].add(int(r["since"]))
    for key in tracks if scene_cuts else ():
        cuts[(int(key[0]), int(key[1]))].update(int(f) for f in scene_cuts)
    return {k: sorted(v) for k, v in cuts.items()}


def appearance_cuts(evidence, cfg=None):
    """{(kamera, yerel id): kareler}: bir gözlemin ReID vektörü izin son APPEARANCE_WINDOW gözleminin ortalamasına
    APPEARANCE_COS'tan az benziyorsa (Evidence.drift) yerel takipçi izi başka bir kişiyle sürdürmüş olabilir; iz o
    karede bölünür. Gereksiz bölme zararsızdır: parçalar aynı kişinin başka kameralardaki düğümleriyle kenar kurar ve
    kümelemede yeniden birleşir; kenarsız kısa parçalar absorb() ile komşu parçanın kimliğini alır."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    drift = getattr(evidence, "drift", {})
    out = {}
    for key, items in drift.items():
        cuts = sorted(int(f) for f, cos in items if cos < cfg.appearance_cos)
        if cfg.persist_cos is not None:
            cuts = _persistent(cuts, evidence.clean.get(key, []), cfg)
        if cuts:
            out[(int(key[0]), int(key[1]))] = cuts
    # Devralma: bir iz bittiğinde aynı kamerada süren başka bir iz onun kişisini devralmış olabilir (yan yana geçen iki
    # kişide takipçi kutuyu öbürüne kaydırır, eski kişi yeni bir izle sürer). Süren izin bitişten sonraki görünüşü
    # biten izinkine benziyor, kendi önceki görünüşüne benzemiyorsa iz bitiş anında bölünür.
    if cfg.takeover_cos is not None:
        clean = {(int(k[0]), int(k[1])): sorted(v, key=lambda x: x[0]) for k, v in evidence.clean.items()}
        # Bitiş: izin son karesi (temiz olmayanlar dahil); kesme ondan sonraki karede, böylece devralan parça biten izle
        # aynı kamerada üst üste binmez (MAX_OVERLAP yasağı).
        ends = {k: max(evidence.frames[k]) + 1 for k, v in clean.items() if v and evidence.frames.get(k)}
        for a, t in ends.items():
            last = [e for f, e in clean[a]][-cfg.takeover_frames:]
            if len(last) < cfg.min_clean:
                continue
            ma = unit_mean(last)
            for b, items in clean.items():
                if b == a or b[0] != a[0]:
                    continue
                before = [e for f, e in items if t - cfg.takeover_span <= f < t - 2][-cfg.takeover_frames:]
                after = [e for f, e in items if t + 2 < f <= t + cfg.takeover_span][:cfg.takeover_frames]
                if len(before) < cfg.min_clean or len(after) < cfg.min_clean:
                    continue
                mb, mf = unit_mean(before), unit_mean(after)
                if (float(mf @ ma) >= cfg.takeover_cos
                        and (cfg.persist_cos is None or float(mb @ mf) < cfg.persist_cos)
                        and float(mf @ ma) > float(mb @ ma)):
                    out[b] = sorted(set(out.get(b, [])) | {int(t)})
    # Takas: iki yerel iz kişileri değiş tokuş ettiğinde biri açıkça, öbürü (örtüşme sırasında karışık görüntüyle)
    # ancak hafifçe değişir. Bir izin kesmesinin SWAP_WINDOW karesi içinde aynı kameradaki başka bir izin görünüşü
    # SWAP_COS'un altına düşüyorsa o iz de en düşük olduğu karede bölünür.
    if cfg.swap_cos is not None:
        by_cam = defaultdict(list)
        for key in drift:
            by_cam[int(key[0])].append(key)
        extra = defaultdict(set)
        for key, cuts in out.items():
            for f in cuts:
                for other in by_cam[key[0]]:
                    if tuple(map(int, other)) == key:
                        continue
                    near = [(cos, int(g)) for g, cos in drift[other]
                            if abs(g - f) <= cfg.swap_window and cos < cfg.swap_cos]
                    if near:
                        extra[(int(other[0]), int(other[1]))].add(min(near)[1])
        for key, fs in extra.items():
            fs = _persistent(sorted(fs), evidence.clean.get(key, []), cfg) if cfg.persist_cos is not None else sorted(fs)
            if fs:
                out[key] = sorted(set(out.get(key, [])) | set(fs))
    return out


def _persistent(cuts, clean, cfg=None):
    """Yalnız kalıcı görünüş değişimleri: art arda (en çok PERSIST_GAP kare arayla) düşen kesmeler bir değişim sayılır;
    değişimden önceki ve sonraki PERSIST_FRAMES temiz karenin ortalamaları PERSIST_COS'tan çok benziyorsa (önden geçen
    biri birkaç kare örttü, sonra aynı kişi) o değişimin kesmeleri atılır. İki yanda yeterli temiz kare yoksa kalır."""
    if not cuts:
        return cuts
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    runs, run = [], [cuts[0]]
    for f in cuts[1:]:
        if f - run[-1] <= cfg.persist_gap:
            run.append(f)
        else:
            runs.append(run)
            run = [f]
    runs.append(run)
    clean = sorted(clean, key=lambda x: x[0])
    keep = []
    for run in runs:
        before = [e for f, e in clean if f < run[0]][-cfg.persist_frames:]
        after = [e for f, e in clean if f > run[-1]][:cfg.persist_frames]
        if len(before) < cfg.min_clean or len(after) < cfg.min_clean:
            if cfg.persist_unverified:
                keep += run
            continue
        if float(unit_mean(before) @ unit_mean(after)) < cfg.persist_cos:
            keep += run
    return keep


def node_cuts(evidence, relabels=(), scene_cuts=(), tracks=(), cfg=None):
    """Düğüm sınırları: sıra düzeltmeleri, sahne kesmeleri ve görünüş değişimleri."""
    cuts = cuts_from_relabels(relabels, scene_cuts, tracks)
    for key, frames in appearance_cuts(evidence, cfg).items():
        cuts[key] = sorted(set(cuts.get(key, [])) | set(frames))
    return cuts


def node_of(cuts):
    def node(cam, local, frame):
        return int(cam), int(local), bisect_right(cuts.get((int(cam), int(local)), []), int(frame))
    return node


def agreement_multiplicity(rows):
    """Satır başına: o uyumun iki gözleminden birinin öbür kamerada en çok kaç kişiyle uyumlu olduğu (uyum değilse 0)."""
    if not len(rows):
        return np.zeros(0, int)
    f = rows[:, RowCol.FRAME]
    ca, la = rows[:, RowCol.CAM_A], rows[:, RowCol.LOCAL_A]
    cb, lb = rows[:, RowCol.CAM_B], rows[:, RowCol.LOCAL_B]
    pos = rows[:, RowCol.RESULT] > 0
    count = defaultdict(int)
    for i in np.flatnonzero(pos):
        count[(f[i], ca[i], la[i], cb[i])] += 1
        count[(f[i], cb[i], lb[i], ca[i])] += 1
    out = np.zeros(len(rows), int)
    for i in np.flatnonzero(pos):
        out[i] = max(count[(f[i], ca[i], la[i], cb[i])], count[(f[i], cb[i], lb[i], ca[i])])
    return out


def camera_normalizer(evidence, cfg=None):
    """Kamera-dengeli normalizasyon: (kamera, vektör) -> normalize vektör. Kameranın bütün gözlemlerinin ortalaması
    çıkarılır ve boyut başına std ile ortalama std'nin APP_SHRINK karışımına bölünür (tam kovaryans 512 boyutta tekil).
    Gözlem kaydı olmayan eski kanıtta değişmez."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    obs, _, emb = evidence.observations()
    if not len(obs) or emb.shape[1] == 0:
        return lambda c, e: e
    emb = emb.astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    stats = {}
    for c in np.unique(obs[:, ObsCol.CAM]).astype(int):
        x = emb[obs[:, ObsCol.CAM] == c]
        sd = x.std(axis=0)
        stats[c] = (x.mean(axis=0), (1 - cfg.app_shrink) * sd + cfg.app_shrink * sd.mean() + 1e-6)
    return lambda c, e: (unit_vector(e) - stats[c][0]) / stats[c][1] if c in stats else e


def prototypes(x, cfg=None):
    """Birim prototipler (APP_PROTOS satır): bir ya da iki öbeğin ortalaması (her öbekte en az MIN_CLEAN kare)."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    x = np.asarray([unit_vector(e) for e in x])
    one = unit_vector(x.mean(axis=0))[None]
    if cfg.app_protos < 2 or len(x) < 2 * cfg.min_clean:
        return one
    lab, a, b = cosine_two_means(x, iters=10, min_cluster=cfg.min_clean)
    return one if lab is None else np.stack([a, b])


def pair_features(evidence, cuts=None, cfg=None, norm=None):
    """{(düğüm a, düğüm b): özellik vektörü} ve {düğüm: kareler kümesi}."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    node = node_of(cuts or {})
    frames = defaultdict(set)
    for (c, l), fs in evidence.frames.items():
        for f in fs:
            frames[node(c, l, f)].add(f)
    if norm is None:
        norm = camera_normalizer(evidence, cfg) if cfg.app_cam_norm else (lambda c, e: e)
    mean = defaultdict(list)
    for (c, l), items in evidence.clean.items():
        for f, e in items:
            mean[node(c, l, f)].append(norm(int(c), np.asarray(e, np.float32)))
    protos = {k: prototypes(np.asarray(v), cfg) for k, v in mean.items() if len(v) >= cfg.min_clean}
    stats = defaultdict(lambda: np.zeros(3))  # birlikte, ağırlıklı uyum, ağırlıklı çelişki
    rows = evidence.all_rows()
    mult = agreement_multiplicity(rows) if cfg.ambiguity else np.ones(len(rows), int)
    vis = {}
    if cfg.occ_vis is not None:
        obs = evidence.observations()[0]
        vis = {(int(f), int(c), int(l)): v for f, c, l, v in zip(obs[:, ObsCol.FRAME], obs[:, ObsCol.CAM],
                                                                obs[:, ObsCol.LOCAL], obs[:, ObsCol.VIS])}
    for (f, ca, la, cb, lb, result, w, border), k in zip(rows[:, :RowCol.ERROR], mult):
        a, b = node(ca, la, f), node(cb, lb, f)
        key = (a, b) if a < b else (b, a)
        s = stats[key]
        s[0] += 1
        if vis and min(vis.get((int(f), int(ca), int(la)), 1.0), vis.get((int(f), int(cb), int(lb)), 1.0)) < cfg.occ_vis:
            w = w * cfg.occ_weight
        if result > 0 and (k <= 1 or cfg.ambiguity_share):
            s[1] += w / max(k, 1) ** cfg.ambiguity_power
        elif result < 0 and not (border and cfg.border_unsure):
            s[2] += w
    feats = {}
    for (a, b), (n, agree, contra) in stats.items():
        has = a in protos and b in protos
        cos = float((protos[a] @ protos[b].T).max()) if has else cfg.missing_cos
        feats[(a, b)] = np.array([agree / n, contra / n, cos, 0.0 if has else 1.0, np.log(n)]), int(n)
    return feats, dict(frames)


LLR_MODEL = dict(kind="llr")   # etiketsiz, kesitin kendi verisinden öğrenilen kenar ağırlıkları (cafe/multicam/pair_llr.py)


def load_model(path=MODEL_PATH):
    """GT ile öğrenilmiş lojistik eşleşme modeli (karşılaştırma için); "llr" verilirse etiketsiz model."""
    if str(path) == "llr":
        return LLR_MODEL
    if str(path) == "logistic":
        path = MODEL_PATH
    if not Path(path).is_file():
        return None
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(model["features"]) != FEATURES:
        raise ValueError(f"{path}: özellikler {model['features']} beklenen {FEATURES} değil")
    return model


def logistic_score(model):
    coef, b = np.asarray(model["coef"], float), float(model["intercept"]) + float(model.get("bias", 0.0))
    return lambda key, f, n: float(f @ coef + b)


def scorer(model, feats, frames, cannot, cfg=None):
    """(çift ağırlığı fonksiyonu (anahtar, özellikler, n) -> log-oran, özet ya da None, öğrenilmiş LLR modeli ya da
    None)."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    if model.get("kind") == "llr":
        fitted = pair_llr.fit(feats, frames, cannot, cfg.llr)
        return (lambda key, f, n: pair_llr.weight(fitted, key, f, n, cfg.llr)), pair_llr.summary(fitted), fitted
    return logistic_score(model), None, None


def edge_weights(feats, model, cfg=None):
    """model: lojistik model sözlüğü ya da scorer()'ın verdiği fonksiyon."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    score = model if callable(model) else logistic_score(model)
    out = {k: score(k, f, n) for k, (f, n) in feats.items() if n >= cfg.min_together}
    if cfg.no_evidence_cap:
        out = {k: (min(v, 0.0) if feats[k][0][0] * feats[k][1] < 1 and feats[k][0][3] == 1 else v) for k, v in out.items()}
    return out


def cannot_links(frames, cfg=None):
    """Aynı kamerada MAX_OVERLAP kareden çok birlikte görülen düğüm çiftleri."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    by_cam = defaultdict(list)
    for k in frames:
        by_cam[k[0]].append(k)
    out = set()
    for nodes in by_cam.values():
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                if len(frames[a] & frames[b]) > cfg.max_overlap:
                    out.add((a, b) if a < b else (b, a))
    return out


def gaec(nodes, weights, cannot):
    """Açgözlü toplamsal kenar daraltma: kümeler listesi."""
    members = {n: {n} for n in nodes}
    owner = {n: n for n in nodes}
    w = defaultdict(float)
    for (a, b), v in weights.items():
        w[(a, b) if a < b else (b, a)] += v
    banned = build_banned(cannot)
    while True:
        best = max(((v, k) for k, v in w.items() if v > 0 and k[1] not in banned[k[0]]), default=None)
        if best is None:
            break
        _, (x, y) = best
        members[x] |= members.pop(y)
        for n in members[x]:
            owner[n] = x
        banned[x] |= banned.pop(y, set())
        for z in banned[x]:
            banned[z].discard(y)
            banned[z].add(x)
        merged = defaultdict(float)
        for (a, b), v in w.items():
            a, b = owner[a], owner[b]
            if a != b:
                merged[(a, b) if a < b else (b, a)] += v
        w = merged
    return list(members.values())


def objective(clusters, weights):
    """Küme içi kenar ağırlıkları toplamı (multicut amacı; büyük olan iyi)."""
    owner = {n: i for i, s in enumerate(clusters) for n in s}
    return float(sum(v for (a, b), v in weights.items() if owner.get(a) is not None and owner.get(a) == owner.get(b)))


def exact_multicut(nodes, weights, cannot, time_limit=None, rounds=None):
    """Kesin multicut: her kenar için ikili x (1 = kesik), en küçük Σ w x; cannot-link
    çiftleri kesik kenar olarak eklenir. Döngü eşitsizlikleri kesme düzlemiyle eklenir: kesik bir kenarın iki ucu kesik
    olmayan kenarlarla bağlıysa, o yol için x_uv <= Σ x_yol (scipy.optimize.milp, HiGHS). Dönüş: (kümeler, durum);
    durum "optimal" değilse (süre / tur sınırı) son tutarlı çözüm döner."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    time_limit = EXACT_TIME if time_limit is None else time_limit
    rounds = EXACT_ROUNDS if rounds is None else rounds
    nodes = sorted(nodes)
    w = defaultdict(float)
    for (a, b), v in weights.items():
        w[(a, b) if a < b else (b, a)] += v
    forced = {(a, b) if a < b else (b, a) for a, b in cannot}
    edges = sorted(set(w) | forced)
    if not edges:
        return [{n} for n in nodes], "optimal"
    index = {e: i for i, e in enumerate(edges)}
    c = np.array([w.get(e, 0.0) for e in edges])
    lb = np.array([1.0 if e in forced else 0.0 for e in edges])
    cycles = []
    status = "optimal"
    for _ in range(rounds):
        cons = []
        if cycles:
            A = lil_matrix((len(cycles), len(edges)))
            for r, (e, path) in enumerate(cycles):
                A[r, index[e]] = 1.0
                for f in path:
                    A[r, index[f]] = -1.0
            cons = [LinearConstraint(A.tocsr(), -np.inf, 0.0)]
        res = milp(c, constraints=cons, integrality=np.ones(len(edges)), bounds=Bounds(lb, np.ones(len(edges))),
                   options=dict(time_limit=time_limit, disp=False))
        if res.x is None:
            return None, f"milp: {res.message}"
        if res.status != 0:
            status = f"süre sınırı ({res.message})"
        x = np.round(res.x).astype(int)
        adj = defaultdict(list)
        for e, xe in zip(edges, x):
            if not xe:
                adj[e[0]].append(e[1])
                adj[e[1]].append(e[0])
        comp = {}
        for n in nodes:
            if n in comp:
                continue
            comp[n] = n
            queue = deque([n])
            while queue:
                u = queue.popleft()
                for v in adj[u]:
                    if v not in comp:
                        comp[v] = n
                        queue.append(v)
        violated = []
        for e, xe in zip(edges, x):
            if xe and comp[e[0]] == comp[e[1]]:
                prev, queue = {e[0]: None}, deque([e[0]])
                while queue and e[1] not in prev:
                    u = queue.popleft()
                    for v in adj[u]:
                        if v not in prev:
                            prev[v] = u
                            queue.append(v)
                path, v = [], e[1]
                while prev[v] is not None:
                    u = prev[v]
                    path.append((u, v) if u < v else (v, u))
                    v = u
                violated.append((e, path))
        if not violated:
            groups = defaultdict(set)
            for n in nodes:
                groups[comp[n]].add(n)
            return list(groups.values()), status
        cycles += violated
    return None, "tur sınırı"


def multicut_bound(nodes, weights, cannot, rounds=30, per_round=3000):
    """Multicut amacının (küme içi ağırlık toplamı) üst sınırı: x kesirli LP gevşetmesi, döngü eşitsizlikleri
    (x_uv <= yol üzerindeki x toplamı) en kısa yol ayrıştırmasıyla eklenir (scipy linprog / HiGHS, csgraph dijkstra).
    GAEC'in amacı bu sınıra yakınsa çözücü kalan hataların nedeni değildir. Dönüş: (sınır, eklenen eşitsizlik)."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, lil_matrix
    from scipy.sparse.csgraph import dijkstra
    nodes = sorted(nodes)
    pos = {n: i for i, n in enumerate(nodes)}
    w = defaultdict(float)
    for (a, b), v in weights.items():
        w[(a, b) if a < b else (b, a)] += v
    forced = {(a, b) if a < b else (b, a) for a, b in cannot}
    edges = sorted(set(w) | forced)
    if not edges:
        return 0.0, 0
    index = {e: i for i, e in enumerate(edges)}
    c = np.array([w.get(e, 0.0) for e in edges])
    bounds = [(1.0 if e in forced else 0.0, 1.0) for e in edges]
    u = np.array([pos[e[0]] for e in edges])
    v = np.array([pos[e[1]] for e in edges])
    cycles, res = [], None
    for _ in range(rounds):
        A = None
        if cycles:
            A = lil_matrix((len(cycles), len(edges)))
            for r, (e, path) in enumerate(cycles):
                A[r, e] = 1.0
                for f in path:
                    A[r, f] = -1.0
            A = A.tocsr()
        res = linprog(c, A_ub=A, b_ub=np.zeros(len(cycles)) if cycles else None, bounds=bounds, method="highs")
        if res.status != 0:
            return None, len(cycles)
        x = np.clip(res.x, 0, 1)
        G = csr_matrix((np.r_[x, x] + 1e-9, (np.r_[u, v], np.r_[v, u])), shape=(len(nodes), len(nodes)))
        dist, pred = dijkstra(G, directed=False, return_predecessors=True)
        gap = x - dist[u, v]
        new = []
        for i in np.argsort(-gap)[:per_round]:
            if gap[i] <= 1e-6:
                break
            path, t = [], v[i]
            while t != u[i]:
                s0 = pred[u[i], t]
                path.append(index[(nodes[s0], nodes[t]) if nodes[s0] < nodes[t] else (nodes[t], nodes[s0])])
                t = s0
            new.append((i, path))
        if not new:
            break
        cycles += new
    return float(c.sum() - res.fun), len(cycles)


def _crossable(cuts, hard, key, a, b):
    """Yerel izin a. ve b. parçaları arasındaki sınırların hiçbiri aşılmaz (hard) değil mi."""
    a, b = sorted((a, b))
    return not set(cuts.get(key, [])[a:b]) & set(hard.get(key, []))


def continuity_edges(frames, cuts, hard, cfg=None):
    """Görünüş değişiminde bölünmüş bir yerel izin ardışık parçaları arasında CONTINUITY ağırlıklı zayıf bir "aynı
    kişi" kenarı: önden geçen biri birkaç kamerada birden görünüşü bozduğunda parçaların hiçbir ortak kanıtı kalmaz;
    bu kenar onları yeniden birleştirir. Yerel iz gerçekten başka kişiye geçtiyse, başka kameralarda iki kişiyi
    birlikte gösteren düğümlerin olumsuz kenarları bu kenardan ağır basar."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    pieces = group_track_pieces(frames)
    out = {}
    for key, track in pieces.items():
        track.sort(key=lambda n: n[2])
        for a, b in zip(track, track[1:]):
            if _crossable(cuts, hard, key, a[2], b[2]):
                out[(a, b)] = cfg.continuity
    return out


def refine(clusters, weights, cannot, rounds=None):
    """GAEC sonrası yerel arama (Keuper vd. 2015'teki KL ailesinin düğüm taşıma adımı): bir düğümü kendi kümesinden
    komşu bir kümeye (ya da tek başına yeni kümeye) taşımak toplam kenar ağırlığını artırıyorsa ve yasak yoksa taşınır;
    iyileşme kalmayınca durulur. Açgözlü birleştirmenin erken ve geri alınamayan kararlarını düzeltir."""
    rounds = REFINE_ROUNDS if rounds is None else rounds
    clusters = [set(s) for s in clusters]
    owner = {n: i for i, s in enumerate(clusters) for n in s}
    adj = build_adjacency(weights)
    banned = build_banned(cannot)
    for _ in range(rounds):
        moved = False
        for n in sorted(owner):
            here = owner[n]
            gain = defaultdict(float)
            for m, v in adj[n].items():
                gain[owner[m]] += v
            stay = gain.get(here, 0.0)
            best, target = 1e-9, None
            for t, v in gain.items():
                if t != here and v - stay > best and not banned[n] & clusters[t]:
                    best, target = v - stay, t
            if target is None and stay < -1e-9 and len(clusters[here]) > 1:
                target = len(clusters)
                clusters.append(set())
            if target is not None:
                clusters[here].discard(n)
                clusters[target].add(n)
                owner[n] = target
                moved = True
        if not moved:
            break
    return [s for s in clusters if s]


def swap_tails(clusters, weights, cannot, frames, window, rounds=10):
    """Kuyruk takası (SWAP_TAILS): A ve B kümelerini T anında ikiye böl (başı T'den önce olan parçalar önce kalır),
    sonraki parçaları değiştir. Kazanç = w(A_önce, B_sonra) + w(B_önce, A_sonra) - w(A_önce, A_sonra) -
    w(B_önce, B_sonra); yasak yoksa ve kazanç pozitifse en iyi takas yapılır, iyileşme kalmayınca durulur."""
    clusters = [set(s) for s in clusters]
    adj = build_adjacency(weights)
    banned = build_banned(cannot)
    start = {n: min(frames[n]) for n in frames}

    def w(xs, ys):
        ys = set(ys)
        return sum(v for x in xs for m, v in adj[x].items() if m in ys)

    for _ in range(rounds):
        best = (1e-6, None)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                A, B = clusters[i], clusters[j]
                if not any(m in B for x in A for m in adj[x]):
                    continue
                sa, sb = sorted({start[n] for n in A}), sorted({start[n] for n in B})
                times = {t for t in sa if any(abs(t - u) <= window for u in sb)}
                for t in times:
                    for tb in {u for u in sb if abs(t - u) <= window}:
                        ab, aa = [n for n in A if start[n] < t], [n for n in A if start[n] >= t]
                        bb, ba = [n for n in B if start[n] < tb], [n for n in B if start[n] >= tb]
                        if not ab or not aa or not bb or not ba:
                            continue
                        gain = w(ab, ba) + w(bb, aa) - w(ab, aa) - w(bb, ba)
                        if gain > best[0] and not any(banned[x] & set(ba) for x in ab) \
                                and not any(banned[x] & set(aa) for x in bb):
                            best = (gain, (i, j, set(ab), set(aa), set(bb), set(ba)))
        if best[1] is None:
            break
        i, j, ab, aa, bb, ba = best[1]
        clusters[i], clusters[j] = ab | ba, bb | aa
    return clusters


def merge_blocked(clusters, weights, cannot, rounds=None, max_blockers=None):
    """Aralarında olumlu ağırlık olan iki küme yalnız birkaç düğüm yüzünden (aynı kamerada öbür kümeyle birlikte
    görülen; örneğin iki kişiyi birden içeren, çoğu örtülü bir kutu) birleşemiyorsa: engelleyen düğümler en uyumlu başka
    kümeye (ya da tek başına) taşınıp iki küme birleştirilir, toplam kenar ağırlığı kesin artıyorsa."""
    rounds = MERGE_ROUNDS if rounds is None else rounds
    max_blockers = MERGE_BLOCKERS if max_blockers is None else max_blockers
    clusters = [set(s) for s in clusters]
    adj = build_adjacency(weights)
    banned = build_banned(cannot)

    def w(n, group):
        return sum(adj[n].get(m, 0.0) for m in group if m != n)

    def intra(group):
        return sum(w(n, group) for n in group) / 2

    for _ in range(rounds):
        best = None
        for i, ci in enumerate(clusters):
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                if not ci or not cj or sum(w(n, cj) for n in ci) <= 0:
                    continue
                for blockers in ({n for n in ci if banned[n] & cj}, {n for n in cj if banned[n] & ci}):
                    if not blockers or len({n[:2] for n in blockers}) > max_blockers:
                        continue
                    merged = (ci | cj) - blockers
                    if any(banned[n] & merged for n in merged):
                        continue
                    delta = intra(merged) - intra(ci) - intra(cj)
                    moves = []
                    groups = defaultdict(set)   # aynı yerel izin parçaları birlikte taşınır (süreklilik kenarları)
                    for n in blockers:
                        groups[n[:2]].add(n)
                    placed = defaultdict(set)
                    for group in groups.values():
                        delta += intra(group)
                        gains = [
                            (sum(w(n, ck | placed[k]) for n in group), k)
                            for k, ck in enumerate(clusters)
                            if k not in (i, j) and ck
                            and not any(banned[n] & (ck | placed[k]) for n in group)
                        ]
                        g, k = max(gains, default=(0.0, None))
                        if g <= 0:
                            g, k = 0.0, None
                        else:
                            placed[k] |= group
                        delta += g
                        moves.append((group, k))
                    if delta > 1e-9 and (best is None or delta > best[0]):
                        best = (delta, i, j, merged, moves)
        if best is None:
            break
        _, i, j, merged, moves = best
        clusters[i], clusters[j] = merged, set()
        for group, k in moves:
            if k is None:
                clusters.append(set(group))
            else:
                clusters[k] |= group
    return [s for s in clusters if s]


def blind_nodes(feats, frames, cfg=None):
    """Hiç kanıtı olmayan düğümler: hiçbir çiftinde 3B uyum ya da çelişki payı (BLIND_INFO) ve temiz ReID yok
    (çoğunlukla örtülü izlerin parçaları). Kümelemede bunları yalnız sabit terimli zayıf kenarlar taşır."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    informed = set()
    for (a, b), (f, n) in feats.items():
        if cfg.blind_min_together and n < cfg.min_together:
            continue   # kenar ağırlığı da almayan (birkaç karelik) çift kanıt sayılmaz
        if f[0] + f[1] >= cfg.blind_info or not f[3]:
            informed.update((a, b))
    return {n for n in frames if n not in informed}


def rejoin_blind_tracks(clusters, frames, cannot, cuts, hard, blind):
    """BLIND_TRACK: hiçbir parçası kanıtlı olmayan iz (ayrılmaz kesmeler arasında) bütün olarak en uzun parçasının
    kümesine taşınır; yasak varsa o parça yerinde kalır."""
    clusters = [set(s) for s in clusters]
    owner = {n: i for i, s in enumerate(clusters) for n in s}
    banned = build_banned(cannot)
    for key, track in group_track_pieces(frames).items():
        if len(track) < 2:
            continue
        track.sort(key=lambda n: n[2])
        runs, cur = [], [track[0]]
        for a, b in zip(track, track[1:]):
            if _crossable(cuts, hard, key, a[2], b[2]):
                cur.append(b)
            else:
                runs.append(cur)
                cur = [b]
        runs.append(cur)
        for run in runs:
            if len(run) < 2 or any(n not in blind for n in run):
                continue
            t = owner[max(run, key=lambda n: len(frames[n]))]
            for n in run:
                if owner[n] != t and not banned[n] & (clusters[t] - {n}):
                    clusters[owner[n]].discard(n)
                    clusters[t].add(n)
                    owner[n] = t
    return [s for s in clusters if s]


def rejoin_blind(clusters, frames, cannot, cuts, hard, blind):
    """Görünüş kesmesiyle bölünmüş bir izin kanıtsız parçaları, aynı izin kanıtlı en yakın parçasının kümesine
    döner (önce öncekine): bu parçalar için tek bilgi yerel takipçinin sürekliliğidir; kümelemede onları en çok üyeli
    komşu kümeye çeken yalnız sabit terimli kenarlardır."""
    clusters = [set(s) for s in clusters]
    owner = {n: i for i, s in enumerate(clusters) for n in s}
    banned = build_banned(cannot)
    pieces = group_track_pieces(frames)
    for key, track in pieces.items():
        if len(track) < 2:
            continue
        track.sort(key=lambda n: n[2])
        for i, n in enumerate(track):
            if n not in blind:
                continue
            for m in (track[i - 1::-1] if i else []) + track[i + 1:]:
                if m in blind or not _crossable(cuts, hard, key, n[2], m[2]):
                    continue
                t = owner[m]
                if t != owner[n] and not banned[n] & (clusters[t] - {n}):
                    clusters[owner[n]].discard(n)
                    clusters[t].add(n)
                    owner[n] = t
                break
    return [s for s in clusters if s]


def absorb(clusters, frames, cannot, cuts, hard, max_frames=None):
    """Görünüş değişiminde bölünmüş bir yerel izin, kümelemede başka hiçbir düğümle birleşmemiş kısa parçaları (en çok
    max_frames kare; "yalnız parça") izin en yakın yalnız olmayan parçasının kümesine katılır, önce sonrakine."""
    max_frames = ABSORB_FRAMES if max_frames is None else max_frames
    clusters = [set(s) for s in clusters]
    owner = {n: i for i, s in enumerate(clusters) for n in s}
    banned = build_banned(cannot)
    pieces = group_track_pieces(frames)
    for track in pieces.values():
        track.sort(key=lambda n: n[2])
        lone = {n for n in track if len(track) > 1 and len(clusters[owner[n]]) == 1 and len(frames[n]) <= max_frames}
        for i, n in enumerate(track):
            if n not in lone:
                continue
            for m in track[i + 1:] + track[i - 1::-1] if i else track[i + 1:]:
                t = owner[m]
                if m in lone or not _crossable(cuts, hard, n[:2], n[2], m[2]):
                    continue
                if not banned[n] & clusters[t]:
                    clusters[owner[n]].clear()
                    clusters[t].add(n)
                    owner[n] = t
                break
    return [s for s in clusters if s]


def attach_short(clusters, frames, cannot, feats, model, max_frames=None, only=None, attach_min=None):
    """Kümelemede yalnız kalan kısa düğümler (en çok max_frames kare): birlikte görüldükleri her karenin kanıtıyla
    kümelere toplam ağırlıkları hesaplanır; en yüksek ve olumlu olan, yasaksız kümeye katılırlar."""
    max_frames = ATTACH_FRAMES if max_frames is None else max_frames
    attach_min = ATTACH_MIN if attach_min is None else attach_min
    clusters = [set(s) for s in clusters]
    owner = {n: i for i, s in enumerate(clusters) for n in s}
    banned = build_banned(cannot)
    score = model if callable(model) else logistic_score(model)
    near = defaultdict(list)
    for (a, b), (f, n) in feats.items():
        v = score((a, b), f, n)
        near[a].append((b, v))
        near[b].append((a, v))
    for n in sorted(frames, key=lambda n: len(frames[n])):
        if len(clusters[owner[n]]) != 1 or len(frames[n]) > max_frames or (only is not None and n not in only):
            continue
        total = defaultdict(float)
        for m, v in near[n]:
            total[owner[m]] += v
        for t, v in sorted(total.items(), key=lambda x: -x[1]):
            if v <= attach_min:
                break
            if t != owner[n] and not banned[n] & clusters[t]:
                clusters[owner[n]].clear()
                clusters[t].add(n)
                owner[n] = t
                break
    return [s for s in clusters if s]


def node_positions(evidence, node):
    """{düğüm: {kare: (x, y, kalite)}} zemin konumları: 2 = başka bir kameradaki tek (belirsiz olmayan) uyumlu görüntüyle
    üçgenlenmiş (birden çoksa medyan), 1 = tek görüş ayak noktası, 0 = tek görüş omuzlar (varsayılan yükseklikte)."""
    out = defaultdict(dict)
    rows = evidence.all_rows()
    if len(rows):
        tri = defaultdict(list)
        mult = agreement_multiplicity(rows)
        ok = (rows[:, RowCol.RESULT] > 0) & (mult <= 1) & np.isfinite(rows[:, RowCol.X])
        cols = [RowCol.FRAME, RowCol.CAM_A, RowCol.LOCAL_A, RowCol.CAM_B, RowCol.LOCAL_B, RowCol.X, RowCol.Y]
        for f, ca, la, cb, lb, x, y in rows[ok][:, cols]:
            tri[(int(ca), int(la), int(f))].append((x, y))
            tri[(int(cb), int(lb), int(f))].append((x, y))
        for (c, l, f), pts in tri.items():
            x, y = np.median(np.asarray(pts), axis=0)
            out[node(c, l, f)][f] = (float(x), float(y), 2)
    obs, _, _ = evidence.observations()
    for o in obs:
        f, c, l = int(o[ObsCol.FRAME]), int(o[ObsCol.CAM]), int(o[ObsCol.LOCAL])
        n = node(c, l, f)
        if f not in out[n] and np.isfinite(o[ObsCol.FX]):
            out[n][f] = (float(o[ObsCol.FX]), float(o[ObsCol.FY]), 1 if o[ObsCol.FEET] > 0 else 0)
    return out


def _ends(frames, positions, times, cfg=None):
    """Düğüm başına (başlangıç, bitiş): (zaman, konum, en düşük kalite) ya da None. Uç konumu ilk / son TEMP_END
    konumlu karenin (önce en iyi kaliteliler) medyanı."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    starts, ends = {}, {}
    for n, fs in frames.items():
        pos = positions.get(n, {})
        order = sorted(fs)
        for side, seq in ((starts, order), (ends, order[::-1])):
            got = [(f, pos[f]) for f in seq[:4 * cfg.temp_end] if f in pos]
            if not got:
                continue
            best = max(p[2] for _, p in got)
            pick = [p for _, p in got if p[2] == best][:cfg.temp_end]
            xy = np.median(np.array([p[:2] for p in pick]), axis=0)
            side[n] = (times(seq[0]), xy, best)
    return starts, ends


def velocity_cannot(frames, starts, ends, cfg=None):
    """Biri bittikten VEL_WINDOW saniye içinde öbürü başlayan iki düğüm, aradaki uzaklık VEL_MAX hızla aşılamıyorsa
    aynı kişi olamaz (kamera fark etmez)."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    out = set()
    if cfg.vel_max is None:
        return out
    begun = sorted((s[0], n) for n, s in starts.items())
    times = [t for t, _ in begun]
    for u, (tu, xu, qu) in ends.items():
        if qu < 1:
            continue
        for i in range(bisect_right(times, tu), bisect_right(times, tu + cfg.vel_window)):
            v = begun[i][1]
            tv, xv, qv = starts[v]
            if v == u or qv < 1:
                continue
            slack = cfg.vel_slack + (0 if min(qu, qv) == 2 else .5)
            if np.linalg.norm(xv - xu) > cfg.vel_max * (tv - tu) + slack:
                out.add((u, v) if u < v else (v, u))
    return out


def xcam_cannot(evidence, node, strong, cfg=None):
    """Kameralar arası cannot-link: en az XCAM_CANNOT_MIN eş-görünür karede (kenara değmeyen) medyan üçgenleme hatası
    max(XCAM_CANNOT_ERR, kamera çiftindeki güçlü eşlerin medyanı + XCAM_CANNOT_MAD x MAD) üstünde olan düğüm çiftleri.
    Tek bir gürültülü kare değil, sürekli uyuşmazlık veto eder."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    if cfg.xcam_cannot_err is None:
        return set()
    rows = evidence.all_rows()
    if not len(rows) or not np.isfinite(rows[:, RowCol.ERROR]).any():
        return set()
    errs = defaultdict(list)
    ok = (rows[:, RowCol.BORDER] == 0) & np.isfinite(rows[:, RowCol.ERROR])
    cols = [RowCol.FRAME, RowCol.CAM_A, RowCol.LOCAL_A, RowCol.CAM_B, RowCol.LOCAL_B, RowCol.ERROR]
    for f, ca, la, cb, lb, err in rows[ok][:, cols]:
        a, b = node(ca, la, f), node(cb, lb, f)
        errs[(a, b) if a < b else (b, a)].append(err)
    med = {k: float(np.median(v)) for k, v in errs.items() if len(v) >= cfg.xcam_cannot_min}
    per = defaultdict(list)
    for k in strong:
        if k in med:
            per[(k[0][0], k[1][0])].append(med[k])
    limit = {c: float(np.median(v) + cfg.xcam_cannot_mad * np.median(np.abs(np.asarray(v) - np.median(v))))
             for c, v in per.items()}
    return {k for k, m in med.items() if m > max(cfg.xcam_cannot_err, limit.get((k[0][0], k[1][0]), 0.0))}


def _end_looks(evidence, node, frames, cfg=None, norm=None):
    """Düğüm başına (ilk, son) TEMP_END temiz ReID ortalaması (APP_CAM_NORM açıkken normalize uzayda)."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    if norm is None:
        norm = camera_normalizer(evidence, cfg) if cfg.app_cam_norm else (lambda c, e: e)
    clean = defaultdict(list)
    for (c, l), items in evidence.clean.items():
        ci = int(c)
        for f, e in items:
            clean[node(c, l, f)].append((f, norm(ci, np.asarray(e, np.float32))))
    out = {}
    for n, items in clean.items():
        items.sort(key=lambda x: x[0])
        if len(items) < 2:
            continue
        out[n] = (unit_mean([e for _, e in items[:cfg.temp_end]]),
                  unit_mean([e for _, e in items[-cfg.temp_end:]]))
    return out


def temporal_edges(frames, starts, ends, looks, app_curve, cannot, scene_cuts=(), cfg=None):
    """Aynı kamerada biri bittikten sonra TEMP_GAP içinde başlayan iki düğüm (farklı yerel izler) arasında kenar:
    yerel takipçi kişiyi kaybedip yeni bir izle sürdürdüğünde iki iz aynı kişidir. Arada sahne kesmesi olan düğümler
    bağlanmaz."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    if not cfg.temporal:
        return {}
    cuts = sorted(int(f) for f in scene_cuts)
    by_cam = defaultdict(list)
    for n, s in starts.items():
        by_cam[n[0]].append((s[0], n))
    for v in by_cam.values():
        v.sort()
    out_of, into = defaultdict(list), defaultdict(list)
    for u, (tu, xu, qu) in ends.items():
        begun = by_cam[u[0]]
        times = [t for t, _ in begun]
        for i in range(bisect_right(times, tu), bisect_right(times, tu + cfg.temp_gap)):
            v = begun[i][1]
            if v[:2] == u[:2] or (u, v) in cannot or (v, u) in cannot:
                continue
            if cuts and bisect_right(cuts, min(frames[v])) > bisect_right(cuts, max(frames[u])):
                continue   # arada sahne kesmesi var
            tv, xv, qv = starts[v]
            reach = cfg.temp_speed * (tv - tu) + cfg.temp_slack + (.5 if min(qu, qv) < 1 else 0)
            d = float(np.linalg.norm(xv - xu))
            if d > reach:
                continue
            w = cfg.temp_bias - cfg.temp_pos * d / reach
            if app_curve is not None and u in looks and v in looks:
                w += cfg.llr.beta_app * float(np.interp(float(looks[u][1] @ looks[v][0]), *app_curve))
            out_of[u].append((w, v))
            into[v].append((w, u))
    best_out = {u: {v for _, v in sorted(c, reverse=True)[:cfg.temp_k]} for u, c in out_of.items()}
    best_in = {v: {u for _, u in sorted(c, reverse=True)[:cfg.temp_k]} for v, c in into.items()}
    edges = {}
    for u, cands in out_of.items():
        for w, v in cands:
            if w > 0 and v in best_out[u] and u in best_in.get(v, ()):
                edges[(u, v) if u < v else (v, u)] = w
    return edges


def resolve_duplicates(keys, rows, gid, clusters, weights, cfg=None):
    """Son kontrol (kutu düzeyinde): bir kamerada bir karede aynı kimliği taşıyan birden çok kutu kalmaz."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    if not cfg.dedup:
        return gid, 0
    gid = gid.copy()
    size = defaultdict(int)
    for k in keys:
        size[k] += 1
    owner = {n: i for i, s in enumerate(clusters, 1) for n in s}
    adj = build_adjacency(weights)
    groups = defaultdict(list)
    for i, (c, f) in enumerate(zip(rows.camera.astype(int), rows.frame.astype(int))):
        groups[(c, f)].append(i)
    changed = 0
    for idx in groups.values():
        seen = defaultdict(list)
        for i in idx:
            seen[gid[i]].append(i)
        taken = set(gid[idx])
        for g, members in seen.items():
            if len(members) < 2:
                continue
            members.sort(key=lambda i: (-size[keys[i]], keys[i]))
            for i in members[1:]:
                n = keys[i]
                gain = defaultdict(float)
                for m, v in adj[n].items():
                    gain[owner[m]] += v
                alt = next((t for t, w in sorted(gain.items(), key=lambda x: -x[1]) if w > 0 and t not in taken), None)
                gid[i] = NO_ID if alt is None else alt
                taken.add(alt)
                changed += 1
    return gid, changed


def clean_by_overlap(evidence, max_iou):
    """Temiz görünüşlerden aynı kameradaki başka bir kutuyla IoU'su max_iou'yu aşan kareleri atan sığ kopya
    (kanıtın kendisi değişmez)."""
    obs = evidence.observations()[0]
    iou = {(int(f), int(c), int(l)): v for f, c, l, v in zip(obs[:, ObsCol.FRAME], obs[:, ObsCol.CAM],
                                                             obs[:, ObsCol.LOCAL], obs[:, ObsCol.IOU])}
    view = copy.copy(evidence)
    view.clean = defaultdict(list, {k: [(f, e) for f, e in items if iou.get((int(f), int(k[0]), int(k[1])), 0.0)
                                         <= max_iou] for k, items in evidence.clean.items()})
    return view


def rejoin_returns(clusters, evidence, node, frames, clock, cfg):
    """Dönüş: bir kimlik bütün kameralarda bittikten sonra RETURN_GAP sn içinde başlayan kimlik, en az RETURN_CAMS ortak
    kamerada temiz görünüş ortalamaları RETURN_COS kadar benziyorsa aynı kişidir (masadan kalkıp görüş dışına çıkan ve
    dönen müşteri). Zamanca çakışan kümeler hiç aday olmaz; her küme en çok bir kez birleşir, en benzer çift önce."""
    if cfg.return_cos is None or len(clusters) < 2:
        return clusters
    owner = {n: i for i, s in enumerate(clusters) for n in s}
    sums = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    for (cam, local), items in evidence.clean.items():
        for f, emb in items:
            i = owner.get(node(int(cam), int(local), int(f)))
            if i is None:
                continue
            v = np.asarray(emb, np.float64)
            slot = sums[i][int(cam)]
            slot[0] += 1
            slot[1] = slot[1] + v / max(np.linalg.norm(v), 1e-9)
    protos = {i: {c: s / max(np.linalg.norm(s), 1e-9) for c, (n, s) in cams.items() if n >= 5} for i, cams in sums.items()}
    span = [(min(clock(min(frames[n])) for n in s), max(clock(max(frames[n])) for n in s)) for s in clusters]
    pairs = []
    for a in range(len(clusters)):
        for b in range(len(clusters)):
            gap = span[b][0] - span[a][1]
            if a == b or not 0 < gap <= cfg.return_gap:
                continue
            pa, pb = protos.get(a, {}), protos.get(b, {})
            cos = [float(pa[c] @ pb[c]) for c in pa if c in pb]
            if len(cos) >= cfg.return_cams and np.median(cos) >= cfg.return_cos:
                pairs.append((float(np.median(cos)), a, b))
    used_end, used_start, into = set(), set(), {}
    for _, a, b in sorted(pairs, reverse=True):
        if a in used_end or b in used_start:
            continue
        used_end.add(a)
        used_start.add(b)
        into[b] = a
    if not into:
        return clusters
    def root(i):
        while i in into:
            i = into[i]
        return i
    merged = defaultdict(set)
    for i, s in enumerate(clusters):
        merged[root(i)] |= s
    return list(merged.values())


def staff_cannot(evidence, node, staff, cfg, min_obs=5):
    """Personel parçası (gözlemlerinin en az cfg.staff_sep payı `staff` içinde, çoğunlukla oturmayan) ile masada oturan parça (gözlemlerinin en az
    cfg.staff_seated payında oturuyor ve masada) arasındaki çiftler. staff: personel bölgesinde ya da kasa arkasında
    görülen (kamera, yerel id, kare) gözlemleri (cafe.multicam.staff.zone_observations)."""
    if cfg.staff_sep is None or not staff:
        return set()
    obs = evidence.observations()[0]
    if not len(obs):
        return set()
    col = {c: i for i, c in enumerate(OBS_COLS)}
    total, in_staff, seated = defaultdict(int), defaultdict(int), defaultdict(int)
    track_total, track_seated = defaultdict(int), defaultdict(int)
    for r in obs:
        f, c, l = int(r[col["frame"]]), int(r[col["cam"]]), int(r[col["local"]])
        n = node(c, l, f)
        sit = r[col["posture"]] == 1 and r[col["table"]] >= 0
        total[n] += 1
        in_staff[n] += (c, l, f) in staff
        seated[n] += sit
        track_total[c, l] += 1
        track_seated[c, l] += r[col["table"]] >= 0
    workers = [n for n, k in total.items() if k >= min_obs and in_staff[n] >= cfg.staff_sep * k
               and seated[n] < cfg.staff_seated * k]
    # Oturan müşteri: parçası çoğunlukla masada oturan ya da yerel izinin tamamı çoğunlukla bir masaya atanmış (duruşa
    # bakılmaz: cam4 masadaki müşteriyi çoğu karede ayakta sanıyor). Kalkınca ayaktaki parçası da personelle birleşmez
    # (A_s02 cam4: masadan kalkan müşteri 10 sn kasiyerin kimliğini alıyordu).
    sitters = [n for n, k in total.items() if k >= min_obs and (
        seated[n] >= cfg.staff_seated * k or track_seated[n[:2]] >= cfg.staff_seated * track_total[n[:2]])]
    return {(a, b) if a < b else (b, a) for a in workers for b in sitters if a != b}


def staff_cut_tracks(evidence, staff, cuts, cfg):
    """{yerel iz: kalan görünüş kesmeleri}: personel bölgesinde gözlemi olan izlerde iki yanındaki parçanın ikisi de
    (gözlemlerinin en az cfg.staff_sep payı) personel bölgesinde olan kesmeler düşer."""
    if cfg.staff_sep is None or not staff:
        return {}
    keys = {(c, l) for c, l, _ in staff} & set(cuts)
    if not keys:
        return {}
    obs = evidence.observations()[0]
    col = {c: i for i, c in enumerate(OBS_COLS)}
    frames = defaultdict(list)
    for r in obs:
        key = int(r[col["cam"]]), int(r[col["local"]])
        if key in keys:
            frames[key].append(int(r[col["frame"]]))
    out = {}
    for key in keys:
        fs = np.array(sorted(frames[key]))
        bounds = [fs.min() if len(fs) else 0] + list(cuts[key]) + [fs.max() + 1 if len(fs) else 1]
        share = []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            seg = fs[(fs >= lo) & (fs < hi)]
            share.append(np.mean([(*key, int(f)) in staff for f in seg]) if len(seg) else 1.0)
        out[key] = [cut for i, cut in enumerate(cuts[key])
                    if not (share[i] >= cfg.staff_sep and share[i + 1] >= cfg.staff_sep)]
    return out


def assign(rows, evidence, model, relabels=(), scene_cuts=(), times=None, cfg=None, staff=None):
    """rows: DataFrame (frame, camera, local_id; time_sec varsa zaman ondan); scene_cuts: sahne kesmesinden sonraki ilk
    kareler; times: {kare: saniye} (yoksa time_sec ya da kare / FPS); cfg: ClusterConfig (varsayılan modül sabitleri);
    staff: personel bölgesindeki (kamera, yerel id, kare) gözlemleri (staff_cannot).
    Dönüş: (global kimlikler, rapor). Kimlikler 1'den başlar ve kümenin ilk göründüğü kareye göre sıralanır."""
    cfg = ClusterConfig.from_globals() if cfg is None else cfg
    if cfg.clean_iou is not None:
        evidence = clean_by_overlap(evidence, cfg.clean_iou)
    tracks = set(evidence.frames) | set(zip(rows.camera, rows.local_id))
    hard = cuts_from_relabels(() if cfg.relabel_soft else relabels, scene_cuts, tracks)
    app_cuts = appearance_cuts(evidence, cfg)
    # Personel bölgesinde kalan iz görünüşe göre bölünmez: önünden geçen müşteriler kırpıntıyı bozuyor ve kopan parça
    # başka bir personele katılıyordu (A_s02: cam2 kasiyeri 84. sn'den sonra cam1 baristasının kimliğini aldı). Kesme
    # yalnız iki yanındaki parçanın ikisi de personel bölgesindeyse kalkar: yerel iz kasadaki müşteriden baristaya
    # atlıyorsa (A_s01 cam1) o kesme kalır.
    app_cuts.update(staff_cut_tracks(evidence, staff, app_cuts, cfg))
    cuts = {k: list(v) for k, v in cuts_from_relabels(relabels, scene_cuts, tracks).items()}
    for key, fs in app_cuts.items():
        cuts[key] = sorted(set(cuts.get(key, [])) | set(fs))
    norm = camera_normalizer(evidence, cfg) if cfg.app_cam_norm else (lambda c, e: e)
    feats, frames = pair_features(evidence, cuts, cfg, norm=norm)
    node = node_of(cuts)
    keys = [node(c, l, f) for f, c, l in zip(rows.frame, rows.camera, rows.local_id)]
    for k, f in zip(keys, rows.frame):
        frames.setdefault(k, set()).add(int(f))
    if times is None and "time_sec" in rows:
        times = dict(zip(rows.frame.astype(int), rows.time_sec.astype(float)))
    clock = (lambda f: times.get(int(f), (int(f) - 1) / cfg.fps)) if times else (lambda f: (int(f) - 1) / cfg.fps)
    cannot = cannot_links(frames, cfg)
    score, llr, fitted = scorer(model, feats, frames, cannot, cfg)
    weights = edge_weights(feats, score, cfg)
    positions = node_positions(evidence, node)
    starts, ends = _ends(frames, positions, clock, cfg)
    strong = fitted["strong"] if fitted is not None else pair_llr.self_labels(feats, cannot, cfg.llr)[0]
    hard_cannot = xcam_cannot(evidence, node, strong, cfg) | velocity_cannot(frames, starts, ends, cfg)
    hard_cannot |= {k for k in staff_cannot(evidence, node, staff, cfg) if k[0] in frames and k[1] in frames}
    looks = _end_looks(evidence, node, frames, cfg, norm=norm)
    temporal = temporal_edges(frames, starts, ends, looks,
                              fitted["app"] if fitted else None, cannot | hard_cannot, scene_cuts, cfg)
    for k, v in temporal.items():
        weights[k] = weights.get(k, 0.0) + v
    same_cam = cannot
    cannot = cannot | hard_cannot
    blind = blind_nodes(feats, frames, cfg) if cfg.blind_info is not None else set()
    if cfg.blind_exclude:
        weights = {k: v for k, v in weights.items() if k[0] not in blind and k[1] not in blind}
    for k, v in continuity_edges(frames, cuts, hard, cfg).items():
        weights[k] = weights.get(k, 0.0) + v
    clusters = refine(gaec(sorted(frames), weights, cannot), weights, cannot, rounds=cfg.refine_rounds)
    if cfg.merge_rounds:
        clusters = refine(merge_blocked(clusters, weights, cannot, rounds=cfg.merge_rounds,
                                        max_blockers=cfg.merge_blockers),
                          weights, cannot, rounds=cfg.refine_rounds)
    if cfg.swap_tails is not None:
        clusters = refine(swap_tails(clusters, weights, cannot, frames, cfg.swap_tails), weights, cannot,
                          rounds=cfg.refine_rounds)
    solver = dict(gaec_objective=round(objective(clusters, weights), 2))
    if cfg.solver == "bound":
        bound, n = multicut_bound(frames, weights, cannot)
        solver.update(lp_bound=round(bound, 2) if bound is not None else None, cycle_inequalities=n)
    if cfg.solver == "exact":
        exact, status = exact_multicut(frames, weights, cannot, time_limit=cfg.exact_time, rounds=cfg.exact_rounds)
        solver.update(exact_status=status)
        if exact is not None:
            solver.update(exact_objective=round(objective(exact, weights), 2))
            clusters = exact
    if blind:
        clusters = rejoin_blind(clusters, frames, cannot, cuts, hard, blind)
        if cfg.blind_track:
            clusters = rejoin_blind_tracks(clusters, frames, cannot, cuts, hard, blind)
    clusters = absorb(clusters, frames, cannot, cuts, hard, max_frames=cfg.absorb_frames)
    clusters = attach_short(clusters, frames, cannot, feats, score, max_frames=cfg.attach_frames,
                            attach_min=cfg.attach_min)
    if cfg.blind_exclude and blind:
        clusters = attach_short(clusters, frames, cannot, feats, score, max_frames=10 ** 9, only=blind,
                                attach_min=cfg.attach_min)
    clusters = rejoin_returns(clusters, evidence, node, frames, clock, cfg)
    clusters.sort(key=lambda s: (min(min(frames[n]) for n in s), min(s)))
    label = {n: i for i, s in enumerate(clusters, 1) for n in s}
    gid = np.array([label[k] for k in keys], int)
    gid, deduped = resolve_duplicates(keys, rows, gid, clusters, weights, cfg)
    report = dict(method="tracklet", nodes=len(frames), cut_tracks=len(cuts_from_relabels(relabels)),
                  scene_cuts=[int(f) for f in scene_cuts],
                  appearance_cuts=sum(map(len, app_cuts.values())), edges=len(weights),
                  positive_edges=sum(v > 0 for v in weights.values()), ids=len(clusters),
                  pair_model=model.get("kind", "logistic"), temporal_edges=len(temporal), deduplicated_boxes=deduped,
                  solver=solver,
                  cannot_links=dict(same_camera=len(same_cam), cross_camera_3d=len(hard_cannot - same_cam)))
    if llr is not None:
        report["llr"] = llr
    return gid, report
