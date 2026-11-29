# Tek Kameralı Kişi Takibi ve Masa Doluluğu Tespiti

Bu proje, kafe ortamındaki sabit kameralardan alınan görüntülerde kişileri tespit eder, kimliklerini zaman
boyunca takip eder, her kişinin oturup oturmadığını (Sitting / Standing) belirler ve bu bilgileri çizilmiş bölgelerle
birleştirerek masa doluluğunu ve personeli çıkarır. Değerlendirme Cafe_Dataset'ten üretilen `cafe_rt` alt kümesi
üzerinde yapılır.

İki pipeline aynı bileşenleri farklı sırayla kullanır:

| Pipeline | Sıra | Duruş kararı |
|---|---|---|
| `pose_tracking_lstm` | Pose → Tracking → LSTM | Her track'in son 15 karesine bakılır |
| `pose_lstm_tracking` | Pose → LSTM → Tracking | Her tespit tek kareyle sınıflandırılır, sonra track başına yumuşatılır |

## Yöntem

**Tespit.** `yolo26s_pose_ft.pt`, Café görüntülerinde ince ayar yapılmış bir YOLO26s-pose modelidir. Her kişi için
kutu ve 17 COCO keypoint'i üretir. Güven eşiği 0.1'dir; düşük skorlu kutular tracker'ın eşleştirmesinde kullanılır.

**Görünüş vektörü.** `osnet_x1_0_cafe.pt`, MSMT17 üzerinde eğitilmiş OSNet x1_0'ın Cafe_Dataset'in değerlendirmede
kullanılmayan mekânlarıyla (E ve F dışı kameralar) ince ayarlanmış hâlidir. Her kişi kırpıntısı için 512 boyutlu,
birim uzunlukta bir vektör üretir.

**Tracking.** Deep OC-SORT (boxmot 26.0.0) kutuları IoU ve görünüş benzerliğiyle eşleştirir. Ardından `Relinker`,
ilk karelerindeki yeni bir track'i son 2 saniyede kaybolmuş ve yürüme mesafesindeki track'lerle yalnızca görünüşe
göre karşılaştırır; benzerlik eşiği aşılırsa eski kimliği verir. Ayarlar `configs/deepocsort.yaml` dosyasındadır.

**Duruş.** LSTM (32 gizli birim, 16 birimlik tam bağlı katman, 2 sınıf), kutuya göre normalize edilmiş keypoint'ler
ile kutu geometrisi ve hareketinden oluşan 57 özellik kullanır. Etiket ancak yeni karar 0.7'den yüksek güvenle iki
kare üst üste gelirse değişir. Kasaya değen ve bacakları görünmeyen kişi ayakta kabul edilir.

**Bölgeler.** Her kamera için `zones.json` dosyasında masa, kasa, personel, sıra ve ayna çokgenleri bulunur
(`tools/zone_tool.py` ile çizilir).
- Ayna içindeki tespitler yansıma olarak atılır.
- Masa: Sitting olan kişi, kutu merkezine en yakın masaya atanır (kutu yüksekliğinin 0.6 katı içinde). Kişi bundan
  sonra duruştan bağımsız olarak masada kalır. Masadan kalkmış sayılması için Standing iken ayak noktasının
  oturduğu yerden kutu yüksekliğinin yarısı kadar uzaklaşması, kafasının kutu yüksekliğinin 0.12 katı kadar
  yükselmesi ya da kutu merkezinin 1 saniye boyunca hiçbir masaya yakın olmaması gerekir.
- Masa doluluğu: masada en az bir kişi oturuyorsa masa doludur; son kişi gittikten sonra 3 saniye daha dolu sayılır.
- Personel rolü, alan içinde en az 10 gözlem ve toplamda en az %80 oran sağlandığında kazanılır. Aynı kimlik bu rolü alan dışında da korur. Personel masa sayımına girmez.

## İki kamerada ortak kimlik

E_s01 pilotu, cam15 ve cam16 görüntülerinde doğrulanan kişilere aynı global ID'yi verir.
Yan yana video ve kişi kayıtları `outputs/multicam/E_s01_cam15_cam16/` altında üretilir.

```powershell
python src/run_multicam.py --seq E_s01 --cams 15 16 --calibration configs/E_s01_cam15_cam16.json
```

Pilot, ayaktaki kişiler için zemin homografisini, masada oturanlar için üst gövde noktaları ve görünüş benzerliğini kullanır. Ortak ID videoda `G` etiketiyle, `tracks.csv` içinde `global_id` sütununda görünür. Kalibrasyon aracı, bölge eşlemeleri ve görsel kontrol sonuçları [iki kamera pilot belgesinde](docs/homografi_plan.md) açıklanmıştır.

## Önceki sürümün sonuçları

Tracking, düzeltilmiş GT (`gt_fixed.txt`) ile CLEAR MOT (IoU 0.5) ve IDF1 metrikleriyle ölçülmüştür.

| Pipeline | Dev IDF1 | Dev MOTA | Dev IDSW | Test IDF1 | Test MOTA | Test IDSW |
|---|---|---|---|---|---|---|
| `pose_tracking_lstm` | 0.916 | 0.943 | 56 | 0.840 | 0.837 | 69 |
| `pose_lstm_tracking` | 0.916 | 0.943 | 56 | 0.840 | 0.837 | 69 |

Deep OC-SORT eşleştirmede sınıf bilgisini kullanmadığından iki pipeline'ın tracking sonuçları aynıdır; farklar
yalnızca duruş ve ona bağlı durum etiketlerindedir. 24 videonun toplamında:

| Pipeline | Duruş etiketi değişimi | Durum etiketi değişimi | Sitting oranı |
|---|---|---|---|
| `pose_tracking_lstm` | 599 | 274 | 0.653 |
| `pose_lstm_tracking` | 591 | 289 | 0.658 |

İşleme hızı RTX 3060 Laptop GPU üzerinde 10–23 FPS'tir (tespit, ReID, tracking ve duruş birlikte).

Duruş için `cafe_rt` üzerinde kare bazında etiket yoktur. LSTM'in elle etiketlenmiş track'lerdeki doğruluğu
`posture_lstm/evaluate.py` ile ölçülür (32-16-2 modeli, histerezisle: genel doğruluk 0.943).

## Kurulum

Python 3.11 ve CUDA destekli bir GPU önerilir.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install boxmot==26.0.0 --no-deps
```

boxmot bağımlılıklarıyla kurulursa opencv sürümünü düşürür; bu nedenle `--no-deps` ile kurulur ve gereken
bağımlılıkları `requirements.txt` içinde listelenmiştir. Pipeline boxmot'un iç `_track_detections` fonksiyonunu
kullandığı için sürüm sabittir.

Çalışma zamanı değişiklikleri, çıktı biçimleri ve doğrulama sonuçları [pipeline düzeltmeleri](docs/pipeline_duzeltmeleri.md) belgesindedir.

## Kullanım

```
python src/run_pose_tracking_lstm.py --seq E_s01 --cam 13
python src/run_pose_lstm_tracking.py --seq E_s01 --cam 13
python src/run_pose_tracking_lstm.py --video kayit.mp4
python src/run_pose_tracking_lstm.py --video kayit.mp4 --zones kamera.json --debug-decisions
```

Seçenekler: `--seq`, `--cam` (veri setinden sekans ve kamera), `--video` (dosyadan; ~5 fps'e seyreltilir),
`--imgsz` (varsayılan 640), `--show` (kareleri pencerede gösterir).

Çıktılar `outputs/<pipeline>/<seq>_camXX/` klasörüne yazılır:

| Dosya | İçerik |
|---|---|
| `tracked.mp4` | Kişiler kimlik ve durumuyla, masalar doluluk rengiyle çizilmiş video |
| `tracks.csv` | `frame, id, x1, y1, x2, y2, score, posture, state, table, source_frame, source_time_sec` |
| `tables.csv` | `frame, table, occupied, seated, source_frame, source_time_sec` |

Tracking değerlendirmesi:

```
python tools/eval_mot.py --dir outputs/pose_tracking_lstm
python tools/eval_mot.py --dir outputs/pose_lstm_tracking
```

## Dizin Yapısı

```
src/
  run_pose_tracking_lstm.py   Pose → Tracking → LSTM
  run_pose_lstm_tracking.py   Pose → LSTM → Tracking
  common.py                   Kaynak okuma, tespit, Deep OC-SORT, bölge kararları, çıktı
  reid.py                     OSNet görünüş vektörleri ve Relinker
  lstm_posture.py             Track bazlı ve kare bazlı LSTM duruş sınıflandırma
  zones.py                    Bölgeler, masa takibi, masa doluluğu, personel
  draw.py, config.py
configs/deepocsort.yaml       Tracker ve Relinker ayarları
models/                       Pose, ReID (ince ayarlı ve MSMT17) modelleri
posture_lstm/                 LSTM modeli, eğitim verisi üretimi, eğitim ve değerlendirme
posture_cls/                  Duruş etiketleme araçları ve elle etiketlenmiş örnekler
reid/                         ReID kırpıntı üretimi ve OSNet ince ayarı
tools/eval_mot.py             IDF1 / MOTA / IDSW
tools/zone_tool.py            Bölge çizme aracı (tarayıcıda, 127.0.0.1:8780)
data/cafe_rt/                 Değerlendirme verisi (bkz. data/cafe_rt/README.md)
```

## Modellerin Yeniden Eğitilmesi

LSTM:

```
python posture_lstm/build_tracks.py --split train
python posture_lstm/build_tracks.py --split eval
python posture_lstm/train.py
python posture_lstm/evaluate.py
```

Etiketler `posture_cls/` altındaki elle gözden geçirilmiş örneklerden ve Cafe_Dataset'in eylem sınıflarından
(Eating/Working → Sitting, Queueing/Ordering → Standing) gelir. `build_tracks.py`, `Cafe_Dataset.zip` dosyasına
ihtiyaç duyar (yolu `posture_cls/sample_crops.py` içinde tanımlıdır).

ReID:

```
python reid/make_crops.py --zip <Cafe_Dataset.zip yolu>
python reid/train.py
```

Değerlendirme mekânları (E: kamera 13–16, F: kamera 5–8) ReID eğitimine dahil edilmez.

## Veri Seti Notları

- `gt.txt` dosyalarında kimlikler klip içi satır sırasına göre verildiğinden hareket eden kişiler klip sınırlarında
  yeni kimlik alır. Doğrulanan 62 durum birleştirilerek `gt_fixed.txt` oluşturulmuştur; orijinal dosyalar
  değiştirilmemiştir.
- Sekanslar üst üste binen kliplerden oluşur: klip sınırlarında 2–5 kare birebir tekrar eder ve video kısa bir süre
  geri sarar. Bu kareler şu anda atlanmamaktadır.

## Bilinen Sınırlamalar

- Bacakları görünmeyen ya da kollarını kaldıran oturan kişilere zaman zaman Standing denir. Masa durumu bundan
  etkilenmez, ancak duruş etiketi etkilenir.
- Tabela ve dekor gibi bazı nesneler kişi olarak tespit edilir.
- Masa doluluğu için GT bulunmadığından doğruluğu sayısal olarak ölçülmemiştir.
