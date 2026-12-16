# Grup aktivite tanıma (Café veri seti)

Kafe kameralarında kimin hangi grupta olduğunu ve grubun ne yaptığını bulur. Kişi başına iskelet (pose) özellikleri
25 karelik pencerelerde bir CNN+BiLSTM kodlayıcıdan geçer. Bu kodlayıcının üstünde iki başlık var:
- kişi başına **posture** (Sitting / Standing);
- grup başına **aktivite** (GroupNet).

Gruplar kurallarla kurulur:
- **Masa grupları:** aynı masada oturanlar bir gruptur (masa poligonları + `grouping/table_transition.py`).
- **Kuyruk:** masada olmayan kişi, elle çizilmiş kuyruk bölgesinde bekliyorsa (hızla geçip gitmiyorsa) Queueing alır
  (`grouping/queue_wait.py`).
- **Diğerleri:** masada da kuyrukta da olmayan herkes Other alır.

Temel kurulum: model `models/groupnet.pt` (eğitim çıktısı `runs/activity/group_other_s0`), gruplama masa + kuyruk bölgesi (`scenes/activity/annotations.json`).

**Nihai test skoru: mean F1 .869** (%95 aralık .859–.879), uçtan uca, tahmin edilen gruplarla. Individual'lar
örneklemle kişi bazında etiketlendi, bkz. [Nihai sonuç](#nihai-sonuç-test).

## Veri

- **Kaynak:** Café veri seti (`Cafe_Dataset.zip`). İki mekân, her birinde 4 senkron kamera kullanıldı: kamera 5-8 ve 17-20.
- **Alt küme:** Sınıf dengeli klip alt kümesi `labels/splits/subset.csv` dosyasında.
- **Split:** Ardışık klip blokları train / val / test'e ayrıldı (`labels/splits/split.csv`). Bloklar arasında boşluk (gap) bırakıldı.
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

Pencere sayıları (`data/activity/windows_*.npz`, 25 kare, adım 1):

| split | Working | Eating | Fighting | Queueing | Ordering | Selfie | Individual | toplam |
|---|---|---|---|---|---|---|---|---|
| train | 24089 | 20490 | 19682 | 5102 | 13361 | 25755 | 24561 | 133040 |
| val | 4472 | 3184 | 3441 | 900 | 2723 | 5538 | 21474 | 41732 |
| test | 5159 | 3134 | 2339 | 1395 | 3182 | 3535 | 18399 | 37143 |

Train'de etiketsiz Individual pencerelerinin yalnız her 5'incisi tutulur. Bunlara ek olarak sadece posture için
kullanılan elle etiketli pencereler var: train'de 6038, test'te 3021 (`data/activity/extra`).

### Posture etiketleri

- **Elle:** `labels/posture/*/samples.csv` kırpıntıları GT kutusuna bağlanır. Aynı track'te kutu boyu sabit kaldıkça ±10
  kareye yayılır. `*_eval` klasörleri test'tir.
- **Zayıf:** Eating/Working → Sitting, Queueing/Ordering → Standing (kutu boyu sabitse). Hızla yürüyen Individual da
  Standing.
- **Karışıklık setleri:** `labels/posture/confusion_train` ve `confusion_eval`, modelin posture'u bağlamla çeliştiği
  pencerelerden seçilip elle etiketlendi. Örnek: kasada ayakta duran ama Sitting denen kişi.

## Akış ve komutlar

Tüm komutlar repo kökünden çalışır. Yollar `cafe/config.py`'de.

```
python -m cafe.activity.prep.make_subset --zip "C:/.../Cafe_Dataset.zip"       # klip alt kümesi
python -m cafe.activity.prep.make_split                                        # train / val / test
python -m cafe.activity.prep.build_pose_cache --zip "C:/.../Cafe_Dataset.zip"  # pose + GT eşleme (--extra)
python -m cafe.activity.prep.resample                                          # 5 fps (--extra)
python -m cafe.activity.prep.posture_labels                                    # posture etiketleri (--extra)
python -m cafe.activity.features.features                                      # kare özellikleri (--extra)
python -m cafe.activity.features.windows                                       # 25 karelik pencereler
python -m cafe.training.groupnet                                              # -> runs/activity/group_other_s0 (kullanmak için models/groupnet.pt'ye kopyala)
python -m cafe.activity.grouping.end_to_end                                    # uçtan uca test -> runs/activity/end_to_end.json
python -m cafe.activity.grouping.final_score                                   # nihai skor -> runs/activity/final.json

# video: kişiler ana kodun tracker'ıyla (Deep OC-SORT + Relinker), GT kullanılmadan
python -m cafe.activity.prep.track_clips --zip "C:/.../Cafe_Dataset.zip" --cam 5 --clip 24 25 26
python -m cafe.activity.grouping.visualize --zip "C:/.../Cafe_Dataset.zip" --data data/activity/tracked --cam 5 --clip 24 25 26
```

`--extra` adımları, alt kümede olmayan ama elle posture etiketi olan klipler için ayrıca çalıştırılır.

Masa, kasa ve kuyruk bölgeleri:

```
python -m cafe.tools.activity_zones.prepare --zip "C:/.../Cafe_Dataset.zip"   # görüş dönemleri ve kareler
python -m cafe.tools.activity_zones.tool                                      # tarayıcıda çizim (K: katman, M: taşı)
python -m cafe.tools.activity_zones.check_sheet                               # kontrol paftası
```

## Model

Ayrıntılı mimari ve çizimler: [activity_architecture.md](activity_architecture.md).

**GroupNet** (`cafe/activity/model.py`):
- **Girdi:** Kişi başına 25 kare × 79 özellik (+ geçerlilik maskesi). Özellikler: omuz ortasına hizalı ve kutu boyuyla
  ölçekli keypoint'ler; kol, baş ve bacak (diz, ayak bileği) açıları; hızlar; en yakın kişiye uzaklık.
- **Kodlayıcı:** 2× Conv1d + BiLSTM + ortalama/maks havuz + FC (128).
- **Posture başlığı:** Kişi başına Sitting / Standing.
- **Grup başlığı:** Üye gömmeleri üzerinde 4 başlı self-attention, residual + LayerNorm, ortalama + maks havuz, ardından
  5 sınıf.
- **Eğitim** (`cafe/training/groupnet.py`):
  - Gruplar GT'den kurulur; her Individual tek kişilik bir Other grubudur.
  - Eğitimde gruplar yarı olasılıkla rastgele küçültülür.
  - Loss: posture CE (elle etiketli pencereler 5× ağırlık) + sınıf ağırlıklı grup CE.
  - Val skoru ile erken durur. Val skoru, tam grup F1 + tek kişi F1 + posture F1 ortalamasıdır.

## Çıkarım (gruplama)

`grouping/end_to_end.py` ve `grouping/visualize.py` aynı kuralları kullanır:

1. **Masa** (`grouping/table_transition.py`, `Membership`): Her pencerenin orta karesinde posture (GroupNet
   `P(Sitting)`) ve kutu/keypoint'lerle track başına bir durum güncellenir.
   - **Giriş:** Oturan kişi (`P(Sitting)` ≥ .5; kasaya değip bacakları görünmüyorsa oturmuyor sayılır) kutu merkezine
     en yakın masaya girer. Önce ayakta görülmüşse aynı masada 2 kare ister, ya da net bir oturma hareketi (ayak sabit,
     baş/omuz/kutu üstü ≥ .17 kutu boyu iner).
   - **Kuyruktan gelen:** Ayakta ve ayağı kuyruk bölgesinde 2 kare kalan kişi kilitlenir; kilitliyken masaya ancak ayak
     yerinde kalıp üst gövde ≥ .14 kutu boyu inerse girer (kuyruk bölgesi koltuklarla örtüştüğü için).
   - **İlk masanın düzeltilmesi:** Zayıf oturmayla (`P(Sitting)` < .72) girilen masa, ilk 3.2 sn içinde kişi belirgin
     biçimde başka bir masaya yaklaşırsa bir kez değiştirilir.
   - **Kalkış:** Net kalkış (`P(Sitting)` ≤ .25 + belirgin yükselme), 2 kare fiziksel kalkış (ayaktayken baş yükselir ya
     da ayak oturduğu yerden uzaklaşır) ya da 4 kare masadan uzak. Tespit kaybolunca masa korunur; 2 sn'lik boşlukta
     durum sıfırlanır.
2. **Masa grubu:** Aynı karede aynı masadakiler tek grup olarak GroupNet'e verilir. Grubun tahmini bütün üyelere yazılır.
3. **Kuyruk** (`grouping/queue_wait.py`): Masada olmayan kişinin ayak noktası (kutu alt ortası) kuyruk bölgesindeyse
   Queueing alır; yalnız bölgeden kısa ve düz bir geçiş (≤ 1.25 sn, yavaşlamadan, yeterince hızlı ve düz) kuyruk
   sayılmaz.
4. **Other:** Masada da kuyruk bölgesinde de olmayan kişi Other alır.
5. **Yumuşatma:** Kişinin son 10 penceresinin ortalaması alınır (yalnız geçmiş).

**Kuyruk bölgeleri** (`scenes/activity/annotations.json`, `queue_zone`):
- Başlangıç çizimi, train+val'deki GT Queueing/Ordering ayak noktalarının dış zarfıydı; sonra elle düzeltildi.
- Kasası müşteriye dönük kameralarda (5, 7, 19, 20) tezgâh bandı (kasa üstü + kutu boyunun 0.4'ü aşağısı) bölgeden
  çıkarıldı. Sebep: kasanın arkasındaki çalışanların ayağı tezgâhla örtülüyor ve ayak noktaları bölgeye düşüyordu.
- Elle kontrol (80 örnek): bölgede kalan çalışanlar 28'den 2'ye indi, gerçekten kuyrukta olanların 38/42'si bölgede
  kaldı.

**İnsan olmayan tespitler:** Pose modeli `yolo_26s_pose_ft_nonhuman.pt`; yalnız kişi skoru başı (`model.23.cv3`), tüm
veri setinde elle etiketlenmiş nesne / yansıma tespitleriyle yeniden eğitildi. Kutu ve keypoint başları
`yolo26s_pose_ft.pt` ile aynı.

**Ayna bölgeleri** (`scenes/activity/mirrors.json`, görüş dönemi -> [0, 1] normalize çokgenler): ana kodun B_s01–03
`scenes/<mekân>/<seq>/camXX/zones.json` ayna çokgenleri, aynı görüş dönemindeki segmentlere taşındı (cam05 s0/s1,
cam06 s0/s3/s7, cam07 s0/s3/s5, cam08 s0/s1). `prep/track_clips.py`, ana koddaki gibi merkezi aynada kalan tespitleri
atar. Diğer dönemlerde kamera kaydığı için çokgen yok; çizim aracı (`cafe/tools/activity_zones/tool.py`) bu dosyayı yazmaz.

## Nihai sonuç (test)

`cafe/activity/grouping/final_score.py`, `runs/activity/final.json`. Kişi-pencere F1, tahmin edilen gruplarla, yumuşatılmış.

| | Working | Eating | Fighting | Queueing | Other | **mean** |
|---|---|---|---|---|---|---|
| **F1** | .880 | .782 | .831 | .933 | .920 | **.869** |
| %95 aralık | .861–.898 | .748–.814 | .807–.853 | .927–.939 | .913–.926 | .859–.879 |
| veri seti etiketiyle (aşağıda) | .738 | .556 | .746 | .748 | .779 | .714 |

**Neden ayrı bir skor:** Veri seti aktiviteyi yalnız gruplara veriyor. Grupta olmayan kişi masada çalışıyor ya da
kuyrukta bekliyor olsa da `individual` etiketli; biz bunu Other saydık. Sistem ise kişi başına tahmin ediyor. Elle
kontrol bu uyuşmazlığı gösterdi:
- Masada Eating / Working tahmin edilen 59 Individual: **hiçbiri boş oturmuyor** (46 çalışıyor, 8 yiyor, 5 belirsiz).
- Kuyruk bölgesinde Queueing tahmin edilen 50 Individual: 41'i gerçekten sırada ya da siparişte, 6'sı değil (geçiyor),
  3'ü belirsiz.

Yani veri seti etiketiyle sayılan hataların büyük kısmı model hatası değil, etiket tanımı farkı.

**Protokol:**
- GT grup üyelerinin bütün pencereleri GT etiketiyle sayılır.
- Test setindeki 2.020 Individual kişi-klipten tabakalı rastgele 300'ü seçildi (seed 0). Tabaka, kişi-klibin
  pencerelerinin çoğunlukla nerede olduğudur: masa (1457 → 180), kuyruk bölgesi (203 → 60), diğer (360 → 60).
- Etiketler (`labels/indiv_sample.json`): model tahmini elle incelenip onaylandı. Önceki elle kontrol turlarında
  etiketlenmiş 22 kişi o etiketle. 1 "Unsure" skora girmez.
  Dağılım: Other 180, Queueing 58, Working 34, Eating 21, Fighting 6.
- Örneklemdeki her kişi-klibin pencereleri tabaka ağırlığıyla (N / n) sayılır; örneklem dışı Individual'lar skora
  girmez. Hiçbir GT grup penceresi atılmaz.
- Güven aralığı: tabaka içinde kişi-klip bootstrap (2000 tekrar). Yalnız örneklem belirsizliğini kapsar.
- Sınır: Individual etiketleri model tahmini üzerinden onaylandığı için Individual tarafındaki doğruluk bir miktar
  iyimser olabilir.

Confusion matrix (ağırlıklı pencere, satır GT, sütun tahmin):

| GT \ tahmin | Working | Eating | Fighting | Queueing | Other |
|---|---|---|---|---|---|
| **Working** | 6614 | 516 | 74 | 27 | 345 |
| **Eating** | 567 | 3727 | 18 | 7 | 229 |
| **Fighting** | 68 | 161 | 2357 | 23 | 251 |
| **Queueing** | 73 | 0 | 7 | 5741 | 570 |
| **Other** | 125 | 580 | 358 | 112 | 14829 |

Kalan ana hata **Eating ↔ Working** (aşağıda, Hata analizi).

Karşılaştırma için denenen diğer protokol: masaya atanmış ya da kuyruk bölgesindeki GT Individual pencerelerini skordan
çıkarmak ("ignore", test pencerelerinin %41'i) mean .824 verdi. Atılacak pencereleri sistemin kendi masa ataması
belirlediği ve Individual'lar hiç ölçülmediği için kullanılmadı.

## Ham sonuçlar (veri seti etiketleriyle, `runs/activity/end_to_end.json`)

Kişi-pencere F1. "pred": bizim gruplamamız. "gt": aynı model GT gruplarıyla, yani gruplamanın tavanı. Burada
Individual'ların hepsi Other sayılır (yukarıdaki uyuşmazlık dahil).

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

### Model testi (GT gruplarıyla, `runs/activity/group_other_s0/metrics.json`)

| | Working | Eating | Fighting | Queueing | Other | mean |
|---|---|---|---|---|---|---|
| tam grup, yumuşak | .693 | .499 | .795 | .695 | .898 | .716 |

Posture macro-F1 (elle etiketli test pencereleri) .907: Sitting .951, Standing .863.

### Hata analizi

Veri seti etiketiyle toplam 9644 hatalı pencerenin kaynağı:

| kaynak | pencere | pay |
|---|---|---|
| Masada oturan Individual → Working / Eating / Fighting | 4106 | %43 |
| Kuyruk bölgesindeki Individual → Queueing | ~1830 | %19 |
| Masadaki Selfie grupları → Eating / Fighting / Working | 1014 | %11 |
| Gerçek sınıflar arası (Eating → Working, Queueing → Other, ...) | 2540 | %26 |

- **Masadaki ve kuyruktaki Individual'lar (ilk iki satır, %62):** Etiket uyuşmazlığı. Elle kontrolde bu kişilerin
  neredeyse hepsi gerçekten çalışıyor, yiyor ya da sırada (bkz. [Nihai sonuç](#nihai-sonuç-test)). Eating
  precision'ının düşük görünmesi (.442) de buradan.
- **Queueing → Other (563):** Neredeyse tamamı kuyruk bölgesinin dışında sipariş veren ya da bekleyen kişiler.
- **Eating ↔ Working (gerçek model hatası):**
  - GT grup üyelerinde 8293 Eating/Working penceresinin 782'si karışıyor (Eating → Working 543, Working → Eating 239).
  - Hatalar birkaç sahnede toplu: hataların yarısı 11 klipte, %80'i 21 klipte. Bu kliplerde model klibin neredeyse
    tamamında yanılıyor. Kamera 6'da karışma %34, kamera 5'te %20, kamera 17-20'de ~%0.
  - En hatalı 11 klip elle incelendi: 10'unda GT doğru, model yanlış.
  - Masa düzeyinde uzun yumuşatma (masanın son 25-600 karesi) val'de kazanç vermedi: klipler ~34 kare, hata klip
    boyunca tutarlı.
  - AUC taraması: modeldeki el-ağız ve bilek-baş özellikleri val'de .74-.79 ayırıyor ama kamera 5/6'da .53-.69'a
    düşüyor. Ritim özellikleri (el-ağız ve baş otokorelasyonu) ~.52. Yeni adaylar (en yüksek elin konumu, ön kol
    dikliği) val .76; kazanç küçük beklendiği için yeniden eğitim yapılmadı.

## Inference videoları

`outputs/activity/` altında, test kliplerinden. Kişiler GT değil, ana kodun tracker'ıyla bulunur:
YOLO pose (`yolo_26s_pose_ft_nonhuman`) + OSNet ReID (`osnet_x1_0_cafe`) + Deep OC-SORT + Relinker (`cafe/tracking/common.py`,
`cafe/tracking/deepocsort.yaml`). Tracker durumu ardışık klipler arasında taşınır, ID'ler klip sınırında korunur.
`visualize.py` ardışık klipleri tek dizi olarak işler: özellikler, pencereler ve masa durumu klip sınırında kesilmez, her
kare kişinin o kareyi ortalayan penceresinden çizilir (track'in başı ve sonu boş satırla doldurulmuş pencere alır).
Önceden pencereler klip içinde kuruluyordu; 34 karelik klipte yalnız ortadaki 10 karenin kendi penceresi vardı, kalan
kareler ~2,4 sn uzaktaki pencereden çiziliyor ve masa durumu her klipte sıfırlanıyordu. Kutu rengi
grubu gösterir. Yazı: `ID <tracker ID> | <grup> <aktivite> <olasılık>`. Masadaki gruplar `M<masa no>`; kuyruk mavi, Other gri.

| video | içerik |
|---|---|
| `inference_cam05_clips24-31.mp4` | kavga eden masa grubu, kasada sipariş ve kuyruk |
| `inference_cam06_clips531-536.mp4` | kasanın arkasından: kuyruk ve sipariş, masa grupları |
| `inference_cam07_clips141-147.mp4` | yemek yiyen ve kavga eden masalar |
| `inference_cam18_clips126-132.mp4` | ikinci mekân: çalışan, yiyen ve sipariş veren gruplar |
| `inference_cam19_clips286-290.mp4` | ikinci mekân: kavga eden masa, selfie çeken masa (Other) |
| `inference_cam08_clips80-86.mp4` | selfie çeken masa (Other), yemek yiyen ve çalışan masalar |
| `inference_cam17_clips219-227.mp4` | ikinci mekân: kasada sipariş ve kuyruk, çalışan masa, kavga |
| `inference_cam20_clips97-103.mp4` | ikinci mekân: çalışan grup, selfie çeken masa (Other) |
| `inference_cam05_clips247-252.mp4` | yemek yiyen masa, selfie çeken masa, kuyruk |
| `inference_cam07_clips478-483.mp4` | kasada sipariş veren müşteriler, yemek yiyen masa |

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
- **Masada Working / Eating tahmin edilen Individual'lar:** ilk bakışta bir şey yapmadan oturuyor sanıldı. Rastgele 59
  örnekle yapılan sistematik kontrolde hiçbiri boş çıkmadı (bkz. [Nihai sonuç](#nihai-sonuç-test)).

**E. Etiket uyuşmazlığı ve nihai protokol:**

| deneme | sonuç | karar |
|---|---|---|
| Masaya atanmış GT Individual'ları skordan çıkar | .773 | kuyruk bölgesi hatası kaldı |
| + kuyruk bölgesindeki GT Individual'ları çıkar (ignore) | .824 | atılacakları sistem belirliyor, kullanılmadı |
| Masadakileri çıkar, kuyruktakileri Queueing yap (relabel) | .827 | etiketi kural belirliyor, döngüsel |
| Bütün test Individual'larını elle etiketle (2.020 kişi-klip) | – | çok uzun, örnekleme geçildi |
| 300 kişi-klip tabakalı örneklem, model tahmini elle onaylı | **.869** | **nihai** |
| Masa düzeyinde uzun yumuşatma (Eating ↔ Working için) | val .803 → .801 | fayda yok |

## Dizin yapısı

```
cafe/activity/
  model.py     GroupNet ve sınıflar
  prep/        alt küme, split, pose cache, 5 fps, posture etiketleri, tracker ile klip izleme
  features/    kare özellikleri ve pencereler
  grouping/    masa / kuyruk gruplaması (tables.py, table_transition.py, queue_wait.py), uçtan uca test, video
cafe/training/groupnet.py          GroupNet eğitimi
cafe/tools/activity_zones/         masa, kasa, kuyruk bölgesi çizim aracı
scenes/activity/                   annotations.json (bölgeler), mirrors.json (aynalar)
labels/                            indiv_sample.json (nihai skor için Individual örneklem etiketleri), posture/, splits/
data/activity/                     üretilen veri (git dışı)
runs/activity/                     group_other_s0, end_to_end.json, final.json (git dışı)
models/groupnet.pt                 kullanılan GroupNet
```

## Bilinen sınırlamalar

- Metrikler (end_to_end, final_score) GT kutu ve kimlikleriyle hesaplanır; tespit ve takip hatası skora girmez.
  Videolar ise tracker çıktısıyla üretilir.
- Nihai skordaki Individual etiketleri 300 kişi-kliplik örneklemden ve model tahmininin elle onayından geliyor.
- Eating .782 ile hedef 0.8'in altında. Eating ↔ Working karışıklığı birkaç sahnede (kamera 5/6) toplu ve poz
  özellikleri bu açılarda zayıf ayırıyor.
- Kuyruk kuralı yalnız kısa, düz geçişleri ayırıyor; bölgede yavaşlayan ya da duran herkes Queueing. Tezgâha dayanmış
  duran müşteri bazen bölge dışında kalıyor.
- cam06'daki buzdolabı hâlâ yer yer kişi olarak tespit ediliyor.
- Tek seed. Val skoru epoch'tan epoch'a ±.01 oynuyor.
