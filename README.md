# Kafe Müşteri Takibi ve Aktivite Tanıma

Kafedeki sabit kameralardan kişileri tespit eder ve her kamerada takip eder. Üstüne iki parça kurulu:
- **Aktivite tanıma** (`cafe/activity/`): kim hangi masada, grup ne yapıyor (Working / Eating / Fighting / Queueing /
  Other). Ayrıntı: [docs/activity.md](docs/activity.md), mimari: [docs/activity_architecture.md](docs/activity_architecture.md).
- **Çok kameralı takip** (`cafe/multicam/`): kameralar arasında aynı kişiye aynı ortak kimliği (`G`) verir; masa
  doluluğu, oturma ve sırada bekleme süreleri.

Bütün kod `cafe/` paketindedir ve repo kökünden `python -m cafe.<modül>` ile çalışır. Yollar ve ayarlar tek yerde:
`cafe/config.py`.

## Dizin yapısı

```
cafe/                      bütün kod (Python paketi)
  config.py                ayarlar ve bütün yollar
  dataset.py               Cafe_Dataset.zip dosya adları, GT ölçeği
  tracking/                tek kamera: YOLO pose tespiti, OSNet ReID, Deep OC-SORT + Relinker, duruş LSTM'i,
                           bölgeler (zones.py), tek kamera çalıştırma (run.py), deepocsort.yaml
  activity/                aktivite tanıma: model.py (GroupNet), prep/ (veri hazırlama), features/ (özellik,
                           pencere), grouping/ (masa ve kuyruk kuralları, uçtan uca test, video)
  multicam/                çok kameralı takip: run.py, world_tracking.py (ortak kimlik), kamera modelleri (rig,
                           camera_model, lens), table_stats.py
  training/                eğitim scriptleri: groupnet.py, posture_lstm/, reid/
  tools/                   kalibrasyon, bölge çizme (zone_tool, table_tool, activity_zones/), sekans üretme,
                           değerlendirme, tanıtım videosu
scenes/                    elle çizilmiş mekân geometrisi (git'te)
  activity/                annotations.json (kamera 5-8 ve 17-20, görüş dönemi başına masa / kasa / kuyruk),
                           mirrors.json (ayna çokgenleri)
  E/, F/                   <sekans>/camXX/zones.json (çok kameralı sekansların bölgeleri); E'de ayrıca cameras.json,
                           tables.json (ortak masa no), table_corners.json, transfer.json, kalibrasyon dosyaları
labels/                    elle etiketler (git'te): posture/ (oturuyor / ayakta kırpıntıları), indiv_sample.json,
                           splits/ (aktivite alt kümesi ve train / val / test)
data/                      üretilen veri (git dışı): cafe_rt/ (sekans kareleri, GT), activity/, posture_lstm/, reid_crops/
models/                    kullanılan bütün ağırlıklar (git dışı)
runs/                      eğitim çıktıları (git dışı): activity/, posture_lstm/
outputs/                   videolar ve sonuçlar (git dışı)
tests/                     birim testleri
docs/                      aktivite tanıma belgeleri
```

Mekânlar (CAFE resmi "split by place"): **E** = kamera 13-16 (çok kameralı sekanslar), **F** = kamera 5-8 (aktivite
tanıma ve F_s01-03 sekansları); aktivite tanımadaki ikinci mekân kamera 17-20'dir (A-D'den biri, harfi bilinmiyor).

## Akış

Her kamerada, her karede:

1. **Poz tespiti** — `yolo_26s_pose_ft_nonhuman.pt` (Café görüntülerinde ince ayarlı YOLO26s-pose; kişi skoru başı insan
   olmayan nesneleri bastıracak şekilde yeniden eğitildi, kutu ve keypoint başları `yolo26s_pose_ft.pt` ile aynı): kutu ve 17 keypoint.
2. **Görünüş vektörü** — OSNet x1_0 (`osnet_x1_0_cafe.pt`), 512 boyutlu birim vektör.
3. **Yerel takip** — Deep OC-SORT (boxmot 26.0.0) ve `Relinker` (yeni izi yakında kaybolmuş izle görünüşe göre
   bağlar). Ayarlar: `cafe/tracking/deepocsort.yaml`.
4. **Duruş** — izin son 15 karesi (3 sn) LSTM'e (57 özellik → LSTM 32 → 16 → 2 sınıf) verilir; histerezis ve kasa
   önü kuralıyla yumuşatılır.
5. **Bölgeler** — masa ataması, kasa / sıra bölgesi (`scenes/<mekân>/<seq>/camXX/zones.json`).

Kameralar arası:

6. **Ortak kimlik** (`cafe/multicam/world_tracking.py`) — kişiler zemin planında metre cinsinden izlenir. Bir gözlem, başka
   kamerada görülen bir izle eklem noktalarının üçgenlemesi tutarlıysa (oturanlar için aynı masa) ya da tek kameradan
   kestirilen konumu ve görünüşü uyuyorsa o ize bağlanır. Görüşlerinin çoğu tutarlı olan iki iz birleşir; bir yerel
   ID başka birine geçtiğinde (sıçrama, kalkış, uzun süreli çelişki) bağ koparılır; sıradan çıkan kişilerin
   kimlikleri sıraya girmeden önceki görünüşlerine göre düzeltilir.
7. **İstatistik** (`cafe/multicam/table_stats.py`) — masa dolu / boş dönemleri, kişi başına oturuşlar, sırada bekleme.
   Kişinin duruşu onu gören kameraların çoğunluğuyla belirlenir.

Kamera modelleri (`scenes/<mekân>/<seq>/cameras.json`) tek parametreli bölme lens modeli ve demet ayarlamasıyla kalibre
edilmiştir (aşağıda "Kalibrasyon").

## Kurulum

Python 3.11 ve CUDA destekli bir GPU önerilir.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install boxmot==26.0.0 --no-deps
```

boxmot bağımlılıklarıyla kurulursa opencv sürümünü düşürür; bu yüzden `--no-deps` ile kurulur. Pipeline boxmot'un iç
`_track_detections` fonksiyonunu kullandığı için sürüm sabittir.

**Modeller** repoda değildir (Drive'da); hepsi `models/` altına konur:

| Dosya | Ne |
|---|---|
| `yolo_26s_pose_ft_nonhuman.pt` | poz tespiti (her yerde) |
| `osnet_x1_0_cafe.pt` | ReID görünüş vektörü |
| `posture_lstm.pt` | çok kameralı takipteki duruş LSTM'i |
| `groupnet.pt` | aktivite modeli (GroupNet; eğitim çıktısı `runs/activity/group_other_s0/best.pt`) |
| `yolo26s_pose_ft.pt` | `yolo_26s_pose_ft_nonhuman.pt`'nin temel modeli; kodda kullanılmıyor |
| `best_table_seg.pt`, `osnet_ibn_x1_0_msmt17.pt` | kodda kullanılmıyor |

**Kareler** repoda değildir; `Cafe_Dataset.zip`'ten üretilir:

```
python -m cafe.tools.rebuild_sequence --seq E_k01 --zip <Cafe_Dataset.zip yolu>
```

## Kullanım

Komutlar repo kökünden çalışır. Aktivite tanıma komutları: [docs/activity.md](docs/activity.md).

Çok kameralı takip (2–4 kamera):

```
python -m cafe.multicam.run --seq E_k01 --cams 15 16
python -m cafe.multicam.run --seq E_s01 --cams 13 14 15 16
```

Seçenekler: `--videos` (veri seti yerine kamera başına video), `--reid` (başka OSNet ağırlığı), `--tag` (çıktı adına
ek), `--lag` (çıktı gecikmesi, kare). Çıktı `outputs/multicam/<seq>_camXX_.../`:

| Dosya | İçerik |
|---|---|
| `paired.mp4` / `grid.mp4` | Kameralar yan yana, ortak kimlikler ve masa durumu |
| `tracks.csv` | `frame, time_sec, camera, local_id, global_id, local_table, shared_table, status, posture, zone, x1..y2` |
| `run.json` | Ayarlar, bağ kopmaları, birleşmeler |
| `stats/` | `masalar.csv`, `oturuslar.csv`, `donemler.csv`, `kuyruk.csv`, `ozet.md` |

Tek kamera:

```
python -m cafe.tracking.run --seq E_s01 --cam 13
python -m cafe.tracking.run --video kayit.mp4 --zones kamera.json
```

Yeni bir video kesiti (aynı mekân, yalnız dönmüş kameralar): `python -m cafe.tools.run_clip --input <klasör> --name <ad>`.

Tanıtım videosu (yüzler bulanık):

```
python -m cafe.tools.make_demo --run outputs/multicam/E_k01_cam15_cam16 --seq E_k01 --out demo.mp4
```

Tek kamera takip değerlendirmesi (IDF1 / MOTA / IDSW, `gt_fixed.txt`): `python -m cafe.tools.eval_mot --dir <çıktı klasörü>`.

## Bölgeler

- `cafe/tools/zone_tool.py` — kamera başına masa, kasa, personel, sıra ve ayna çokgenleri (tarayıcıda, 127.0.0.1:8780).
- `cafe/tools/table_tool.py` — masaları dört kamerada köşe köşe, aynı numarayla çizme; `cafe/tools/apply_table_corners.py`
  köşe dosyasını `zones.json` ve `scenes/<mekân>/<seq>/tables.json` dosyalarına yazar. `cafe/tools/seed_table_corners.py` başka
  sekansın köşelerini taşıyarak başlangıç verir.

## Kalibrasyon

1. `cafe/tools/calib_assist.py background` — insansız arka plan görüntüleri.
2. `cafe/tools/calib_lines.py` — kaçış noktalarından lens katsayısı ve odak (`scenes/<mekân>/<seq>/lens_vp.json`).
3. `cafe/tools/landmark_tool.py` — dört kamerada adlandırılmış noktalar ve çizgiler (`scenes/<mekân>/<seq>/landmarks.json`;
   rehber: `docs/landmark_rehberi.md`).
4. `cafe/tools/bundle_calib.py` — demet ayarlaması (`scenes/<mekân>/<seq>/cameras.json`).
5. `cafe/tools/validate_calib.py` — birini dışarıda bırakma, etiketli kişilerle zemin tutarlılığı, bootstrap.
6. `cafe/tools/calib_assist.py seqreg` + `cafe/tools/transfer_seq.py` — kameraları yalnız dönmüş bir sekansa kalibrasyonu ve
   bölgeleri taşır.

## Modellerin eğitimi

Duruş LSTM'i (etiketler `labels/posture/` altındaki elle gözden geçirilmiş örneklerden ve Cafe_Dataset eylem
sınıflarından):

```
python -m cafe.training.posture_lstm.build_tracks --split train --zip <Cafe_Dataset.zip yolu>
python -m cafe.training.posture_lstm.build_tracks --split eval --zip <Cafe_Dataset.zip yolu>
python -m cafe.training.posture_lstm.train
python -m cafe.training.posture_lstm.evaluate
```

ReID (değerlendirme mekânları E ve F eğitime girmez):

```
python -m cafe.training.reid.make_crops --zip <Cafe_Dataset.zip yolu>
python -m cafe.training.reid.train
```

## Testler

```
python -m unittest discover -s tests
```

## Bilinen sınırlamalar

- Yerel takipçi, biri oturan birinin önünden geçerken ya da sırada insanlar birbirini kapatırken yerel ID'yi
  değiştirebilir. Ortak kimlik bunların bir kısmını düzeltir (kalkış, sıçrama, sıra çıkışı), tamamını değil.
- cam13 / cam14 kalibrasyonu cam15 / cam16'ya göre zayıftır; bu kamera çiftleri arasında eşleşme daha düşüktür.
- Kameralar arası doğru kimlik etiketi olmadığından ortak kimlik doğruluğu yalnız yaklaşık ölçülebilir.
- Masa doluluğu için GT yoktur.
