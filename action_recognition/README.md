# Grup aktivite tanıma (Café veri seti)

Kafe kameralarında kimin hangi grupta olduğunu ve grubun ne yaptığını bulur. Kişi başına iskelet (pose) özellikleri
25 karelik pencerelerde bir CNN+BiLSTM kodlayıcıdan geçer. Bu kodlayıcının üstünde iki başlık var:
- kişi başına **posture** (Sitting / Standing);
- grup başına **aktivite** (GroupNet).

Gruplar kurallarla kurulur:
- **Masa grupları:** aynı masada oturanlar bir gruptur (masa poligonları + TableState).
- **Kuyruk:** masada olmayan kişi, ayağı elle çizilmiş kuyruk bölgesindeyse Queueing alır.
- **Diğerleri:** masada da kuyrukta da olmayan herkes Other alır.

Temel kurulum: model `runs/group_other_s0`, gruplama masa + kuyruk bölgesi (`tables/annotations.json`).

## Veri

- **Kaynak:** Café veri seti (`Cafe_Dataset.zip`). İki mekân, her birinde 4 senkron kamera kullanıldı: kamera 5-8 ve 17-20.
- **Alt küme:** Sınıf dengeli klip alt kümesi `splits/subset.csv` dosyasında.
- **Split:** Ardışık klip blokları train / val / test'e ayrıldı (`splits/split.csv`). Bloklar arasında boşluk (gap) bırakıldı.
  Kayıt split başına mekân-klip sayısıdır; her kayıt 4 kamerada kullanılır.

| | train | val | test | gap |
|---|---|---|---|---|
| kamera 5-8 | 220 | 66 | 65 | 11 |
| kamera 17-20 | 283 | 44 | 37 | 12 |

- **Pose:** Pose tespitleri GT kutularına eşlenir. Kişinin kimliği ve sınıfı GT'den gelir. Pose 5 fps'e (6 karede bir) taşınır.

### Sınıflar: veri setinde ne var, biz ne kullandık

Veri setinde her kişinin bir grup etiketi var: `group1`, `group2`, ... ya da `individual`. Aktivite yalnız gruplara
verilmiş. Individual'ların aktivite etiketi yok.

| veri seti sınıfı | bizim sınıfımız | not |
|---|---|---|
| Working | **Working** | |
| Eating | **Eating** | |
| Fighting | **Fighting** | |
| Queueing | **Queueing** | |
| Ordering | **Queueing** | kasada sipariş vermek kuyrukla aynı bağlamda |
| Taking selfie | **Other** | uygulama için anlamlı bir aktivite değil |
| Individual | **Other** | grupta olmayan, aktivite etiketi olmayan kişi |

Veri setindeki 7 etiket 5 sınıfa iniyor. Selfie'yi tamamen çıkarmayı da denedik; daha kötü sonuç verdi (bkz.
[Geçmiş denemeler](#geçmiş-denemeler)). Model "selfie çeken grup = Other" örneklerinden Fighting ve Eating ile ayrımı da öğreniyor.

Pencere sayıları (`data/windows_*.npz`, 25 kare, adım 1):

| split | Working | Eating | Fighting | Queueing | Ordering | Selfie | Individual | toplam |
|---|---|---|---|---|---|---|---|---|
| train | 24089 | 20490 | 19682 | 5102 | 13361 | 25755 | 24561 | 133040 |
| val | 4472 | 3184 | 3441 | 900 | 2723 | 5538 | 21474 | 41732 |
| test | 5159 | 3134 | 2339 | 1395 | 3182 | 3535 | 18399 | 37143 |

Train'de etiketsiz Individual pencerelerinin yalnız her 5'incisi tutulur. Bunlara ek olarak sadece posture için
kullanılan elle etiketli pencereler var: train'de 6038, test'te 3021 (`data/extra`).

### Posture etiketleri

- **Elle:** `posture_cls/*/samples.csv` kırpıntıları GT kutusuna bağlanır. Aynı track'te kutu boyu sabit kaldıkça ±10
  kareye yayılır. `*_eval` klasörleri test'tir.
- **Zayıf:** Eating/Working → Sitting, Queueing/Ordering → Standing (kutu boyu sabitse). Hızla yürüyen Individual da
  Standing.
- **Karışıklık setleri:** `posture_cls/confusion_train` ve `confusion_eval`, modelin posture'u bağlamla çeliştiği
  pencerelerden seçilip elle etiketlendi. Örnek: kasada ayakta duran ama Sitting denen kişi.

## Akış ve komutlar

Tüm komutlar `multi-camera-tracking` kökünden çalışır.

```
python action_recognition/prep/make_subset.py --zip "C:/.../Cafe_Dataset.zip"       # klip alt kümesi
python action_recognition/prep/make_split.py                                        # train / val / test
python action_recognition/prep/build_pose_cache.py --zip "C:/.../Cafe_Dataset.zip"  # pose + GT eşleme (--extra)
python action_recognition/prep/resample.py                                          # 5 fps (--extra)
python action_recognition/prep/posture_labels.py                                    # posture etiketleri (--extra)
python action_recognition/features/features.py                                      # kare özellikleri (--extra)
python action_recognition/features/windows.py                                       # 25 karelik pencereler
python action_recognition/training/train.py                                         # -> runs/group_other_s0
python action_recognition/grouping/end_to_end.py                                    # uçtan uca test -> runs/end_to_end.json

# video: kişiler ana kodun tracker'ıyla (Deep OC-SORT + Relinker), GT kullanılmadan
python action_recognition/prep/track_clips.py --zip "C:/.../Cafe_Dataset.zip" --cam 5 --clip 24 25 26
python action_recognition/features/features.py --data action_recognition/data/tracked
python action_recognition/grouping/visualize.py --zip "C:/.../Cafe_Dataset.zip" --data action_recognition/data/tracked --cam 5 --clip 24 25 26
```

`--extra` adımları, alt kümede olmayan ama elle posture etiketi olan klipler için ayrıca çalıştırılır.

Masa, kasa ve kuyruk bölgeleri:

```
python action_recognition/tables/prepare.py --zip "C:/.../Cafe_Dataset.zip"   # görüş dönemleri ve kareler
python action_recognition/tables/tool.py                                      # tarayıcıda çizim (K: katman, M: taşı)
python action_recognition/tables/check_sheet.py                               # kontrol paftası
```

## Model

Ayrıntılı mimari ve çizimler: [ARCHITECTURE.md](ARCHITECTURE.md).

**GroupNet** (`training/model.py`):
- **Girdi:** Kişi başına 25 kare × 79 özellik (+ geçerlilik maskesi). Özellikler: omuz ortasına hizalı ve kutu boyuyla
  ölçekli keypoint'ler; kol, baş ve bacak (diz, ayak bileği) açıları; hızlar; en yakın kişiye uzaklık.
- **Kodlayıcı:** 2× Conv1d + BiLSTM + ortalama/maks havuz + FC (128).
- **Posture başlığı:** Kişi başına Sitting / Standing.
- **Grup başlığı:** Üye gömmeleri üzerinde 4 başlı self-attention, residual + LayerNorm, ortalama + maks havuz, ardından
  5 sınıf.
- **Eğitim** (`training/train.py`):
  - Gruplar GT'den kurulur; her Individual tek kişilik bir Other grubudur.
  - Eğitimde gruplar yarı olasılıkla rastgele küçültülür.
  - Loss: posture CE (elle etiketli pencereler 5× ağırlık) + sınıf ağırlıklı grup CE.
  - Val skoru ile erken durur. Val skoru, tam grup F1 + tek kişi F1 + posture F1 ortalamasıdır.

## Çıkarım (gruplama)

`grouping/end_to_end.py` ve `grouping/visualize.py` aynı kuralları kullanır:

1. **Masa:** Her pencerenin orta karesinde posture (GroupNet) ve kutu ile TableState (`src/zones.py`) çalışır. Oturan
   kişi kutu merkezine en yakın masaya girer, kalkış kanıtı gelene kadar orada kalır. 2 sn kesintisiz ayakta kalan
   masadan düşer. Kutusu kasaya değen ve bacakları görünmeyen kişi oturuyor sayılmaz.
2. **Masa grubu:** Aynı karede aynı masadakiler tek grup olarak GroupNet'e verilir. Grubun tahmini bütün üyelere yazılır.
3. **Kuyruk:** Masada olmayan kişinin ayak noktası (kutu alt ortası) kuyruk bölgesindeyse Queueing alır.
4. **Other:** Masada da kuyruk bölgesinde de olmayan kişi Other alır.
5. **Yumuşatma:** Kişinin son 10 penceresinin ortalaması alınır (yalnız geçmiş).

**Kuyruk bölgeleri** (`tables/annotations.json`, `queue_zone`):
- Başlangıç çizimi, train+val'deki GT Queueing/Ordering ayak noktalarının dış zarfıydı; sonra elle düzeltildi.
- Kasası müşteriye dönük kameralarda (5, 7, 19, 20) tezgâh bandı (kasa üstü + kutu boyunun 0.4'ü aşağısı) bölgeden
  çıkarıldı. Sebep: kasanın arkasındaki çalışanların ayağı tezgâhla örtülüyor ve ayak noktaları bölgeye düşüyordu.
- Elle kontrol (80 örnek): bölgede kalan çalışanlar 28'den 2'ye indi, gerçekten kuyrukta olanların 38/42'si bölgede
  kaldı.

## Sonuçlar (test, `runs/end_to_end.json`)

Kişi-pencere F1. "pred": bizim gruplamamız. "gt": aynı model GT gruplarıyla, yani gruplamanın tavanı.

| | gt | gt yumuşak | gt klip | pred | **pred yumuşak** | pred klip |
|---|---|---|---|---|---|---|
| Working | .815 | .824 | .812 | .730 | **.738** | .724 |
| Eating | .647 | .647 | .647 | .562 | **.556** | .557 |
| Fighting | .791 | .806 | .799 | .731 | **.746** | .740 |
| Queueing | .844 | .843 | .838 | .742 | **.748** | .741 |
| Other | .879 | .880 | .880 | .778 | **.779** | .775 |
| **mean** | .795 | .800 | .795 | .709 | **.714** | .708 |

### Confusion matrix: kişi-pencere, yumuşatılmış (pred)

Satır GT, sütun tahmin; parantez satır yüzdesi.

| GT \ tahmin | Working | Eating | Fighting | Queueing | Other | recall |
|---|---|---|---|---|---|---|
| **Working** | 4547 (88%) | 239 (5%) | 74 (1%) | 27 (1%) | 272 (5%) | .881 |
| **Eating** | 543 (17%) | 2352 (75%) | 18 (1%) | 0 (0%) | 221 (7%) | .750 |
| **Fighting** | 68 (3%) | 161 (7%) | 1836 (78%) | 23 (1%) | 251 (11%) | .785 |
| **Queueing** | 73 (2%) | 0 (0%) | 7 (0%) | 3934 (86%) | 563 (12%) | .860 |
| **Other** | 1928 (9%) | 2573 (12%) | 648 (3%) | 1955 (9%) | 14830 (68%) | .676 |
| precision | .635 | .442 | .711 | .662 | .919 | |

### Confusion matrix: kişi-klip (pred)

Kişinin klip boyunca ortalama olasılığı.

| GT \ tahmin | Working | Eating | Fighting | Queueing | Other | recall |
|---|---|---|---|---|---|---|
| **Working** | 481 (90%) | 25 (5%) | 8 (1%) | 3 (1%) | 17 (3%) | .901 |
| **Eating** | 69 (19%) | 267 (75%) | 0 (0%) | 0 (0%) | 19 (5%) | .752 |
| **Fighting** | 12 (4%) | 19 (7%) | 211 (78%) | 2 (1%) | 26 (10%) | .781 |
| **Queueing** | 10 (2%) | 0 (0%) | 1 (0%) | 400 (86%) | 53 (11%) | .862 |
| **Other** | 222 (9%) | 293 (12%) | 80 (3%) | 211 (9%) | 1589 (66%) | .663 |
| precision | .606 | .442 | .703 | .649 | .933 | |

### Model testi (GT gruplarıyla, `runs/group_other_s0/metrics.json`)

| | Working | Eating | Fighting | Queueing | Other | mean |
|---|---|---|---|---|---|---|
| tam grup, yumuşak | .693 | .499 | .795 | .695 | .898 | .716 |

Posture macro-F1 (elle etiketli test pencereleri) .907: Sitting .951, Standing .863.

### Hata analizi

Toplam 9644 hatalı pencerenin kaynağı:

| kaynak | pencere | pay |
|---|---|---|
| Masada oturan Individual → Working / Eating / Fighting | 4106 | %43 |
| Kuyruk bölgesindeki Individual → Queueing | ~1830 | %19 |
| Masadaki Selfie grupları → Eating / Fighting / Working | 1014 | %11 |
| Gerçek sınıflar arası (Eating → Working, Queueing → Other, ...) | 2540 | %26 |

- **En büyük hata masadaki Individual'lar:** Masada birlikte oturup bir şey yapmayan kişiler (çoğu 2-4 kişi, sohbet ya
  da telefon), yiyen ya da çalışan gruplardan bu özelliklerle ayrılamıyor. Hepsine doğru Other denseydi mean F1 kabaca
  .81 olurdu.
- **Eating precision'ı düşük (.442):** Eating tahminlerinin yarısı bu kişilerden geliyor.
- **Queueing → Other (563):** Neredeyse tamamı kuyruk bölgesinin dışında sipariş veren ya da bekleyen kişiler.
- **Eating → Working (%17):** Masadaki iki aktivitenin üst gövde hareketleri benziyor.

## Inference videoları

`outputs/action_recognition/` altında, test kliplerinden. Kişiler GT değil, ana kodun tracker'ıyla bulunur:
YOLO pose (`yolo26s_pose_ft`) + OSNet ReID (`osnet_x1_0_cafe`) + Deep OC-SORT + Relinker (`src/common.py`,
`configs/deepocsort.yaml`). Tracker durumu ardışık klipler arasında taşınır, ID'ler klip sınırında korunur. Kutu rengi
grubu gösterir. Yazı: `ID <tracker ID> | <grup> <aktivite> <olasılık>`. Masadaki gruplar `M<masa no>`; kuyruk mavi, Other gri.

| video | içerik |
|---|---|
| `inference_cam05_clips24-31.mp4` | kavga eden masa grubu, kasada sipariş ve kuyruk |
| `inference_cam06_clips531-536.mp4` | kasanın arkasından: kuyruk ve sipariş, masa grupları |
| `inference_cam07_clips141-147.mp4` | yemek yiyen ve kavga eden masalar |
| `inference_cam18_clips126-132.mp4` | ikinci mekân: çalışan, yiyen ve sipariş veren gruplar |
| `inference_cam19_clips286-290.mp4` | ikinci mekân: kavga eden masa, selfie çeken masa (Other) |

## Geçmiş denemeler

Metrikler aşamalar arasında değişti, bu yüzden her aşamadaki sayılar yalnız kendi içinde karşılaştırılabilir:
- **A–C:** 5 sınıf (Selfie dahil, Individual skorlanmaz).
- **D:** Other sınıfı (Individual ve Selfie Other olarak skorlanır).

Uçtan uca sayılar test, yumuşatılmış kişi-pencere mean F1'dir.

**A. Sınıflandırıcı** (GT gruplarıyla, val skoru):

| deneme | sonuç | karar |
|---|---|---|
| Kişi başı MultiTaskNet (activity/context sigmoid başlıkları, eşik val'de), 3 seed | .739 / .747 / .742 | GroupNet çok daha iyi |
| GroupNet, 3 seed | .867 / .860 / .875 | temel oldu |
| GroupNet + üye çifti ilişki özellikleri (relations, attention bias) | .848 | fayda yok, kaldırıldı |
| GroupNet, Individual 6. sınıf | .755 | kaldırıldı |
| Uçtan uca: GroupNet yerine MultiTaskNet olasılıklarının grup ortalaması | .672 (GroupNet .822) | kaldırıldı |

**B. Gruplama** (5 sınıf):

| deneme | sonuç | karar |
|---|---|---|
| Çift modeli (iki kişi aynı grupta mı) + ortalama bağlantılı kümeleme | .844 (GT .858) | masada oturan grupların kimliği kareden kareye değişiyordu |
| Masa grupları + kalanlar karede tek grup (table_rest) | .814 | kalıcı masa kimliği için masa tabanlı gruplamaya geçildi |
| Masa dışı: kasaya ayak mesafesi ≤ 0.75 kutu boyu → Queueing (table_standing) | .800 | yürüyenlere Queueing veriyordu |
| Masa dışı: elle çizilmiş kuyruk bölgesi (table_zone) | .809 | temel oldu |

**C. Bacak özellikleri ve posture:**

| deneme | sonuç | karar |
|---|---|---|
| Diz / ayak bileği özellikleri (79 özellik, önce 61) | val .848; posture'u düzeltti | temel oldu |
| legs_hidden'da yalnız diz/ayak bileği (kalça hariç) | .822 → .800 / .792 | kaldırıldı |
| Elle etiketli karışıklık setiyle posture fine-tune (5× ağırlık) | posture test .870 → .907; karışıklık seti 56/97 → 66/97; uçtan uca .809 → .827 | etiketler veride kaldı |

**D. Other sınıfı** (Individual ve Selfie skorlanır):

| deneme | sonuç | karar |
|---|---|---|
| Other sınıfı, sıfırdan (group_other_s0), eski kuyruk bölgeleri | .698 | |
| Aynısı, bacak + posture fine-tune modelinden fine-tune | .686 | fayda yok |
| group_other_s0 + tezgâh bandı çıkarılmış kuyruk bölgeleri | **.714** | **temel** |
| Masada birlikte oturan Individual'lar eğitimde tek Other grubu + Selfie tamamen çıkarıldı | .705 (aynı skorlamayla temel .733) | Fighting .805 → .721 düştü, kaldırıldı |
| Masa dışı herkes Queueing (simülasyon) | .661 | yürüyenleri Queueing yapıyor |

Elle kontroller:
- **Kuyruk bölgesindeki Individual'lar** (80 örnek): 42 kuyrukta, 10 değil, 28 belirsiz / çalışan. Toptan Queueing
  etiketi verilmedi; çalışanlar için bölgeler düzeltildi.
- **Masada Working / Eating tahmin edilen Individual'lar:** çoğu bir şey yapmadan birlikte oturuyor. Yani model
  yanılıyor, etiket doğru.

## Dizin yapısı

```
action_recognition/
  prep/        alt küme, split, pose cache, 5 fps, posture etiketleri, tracker ile klip izleme
  features/    kare özellikleri ve pencereler
  training/    GroupNet ve eğitim
  grouping/    masa / kuyruk gruplaması, uçtan uca test, video
  tables/      masa, kasa, kuyruk bölgesi çizim aracı ve annotations.json
  splits/      subset.csv, split.csv
  data/        üretilen veri (git dışı)
  runs/        group_other_s0 ve end_to_end.json (git dışı)
```

## Bilinen sınırlamalar

- Metrikler (end_to_end) GT kutu ve kimlikleriyle hesaplanır; tespit ve takip hatası skora girmez. Videolar ise
  tracker çıktısıyla üretilir.
- Masada oturup bir şey yapmayan gruplar Eating / Working ile karışıyor (en büyük hata kaynağı).
- Kuyruk bölgesi kuralı, bölgeden geçen müşteriyi kuyruktakinden ayırmıyor. Tezgâha dayanmış duran müşteri bazen
  bölge dışında kalıyor.
- Tek seed. Val skoru epoch'tan epoch'a ±.01 oynuyor.
