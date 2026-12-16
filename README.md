# Kafe Müşteri Takibi ve Aktivite Tanıma

Kafedeki sabit kameralardan kişileri tespit eder ve her kamerada takip eder. Üstüne iki parça kurulu:
- **Aktivite tanıma** (`cafe/activity/`): kim hangi masada, grup ne yapıyor (Working / Eating / Fighting / Queueing /
  Other). Ayrıntı: [docs/activity.md](docs/activity.md), mimari: [docs/activity_architecture.md](docs/activity_architecture.md).
- **Çok kameralı takip** (`cafe/multicam/`): kameralar arasında aynı kişiye aynı ortak kimliği (`G`) verir; masa
  doluluğu, oturma ve sırada bekleme süreleri. Kimlik yönteminin ayrıntısı ve ölçümleri: [docs/multicam.md](docs/multicam.md).

Bütün kod `cafe/` paketindedir ve repo kökünden `python -m cafe.<modül>` ile çalışır. Yollar ve ayarlar tek yerde:
`cafe/config.py`.

## Mekânlar

Mekân harfleri Cafe_Dataset'teki kamera klasörlerinin sırasına göredir:

| Mekân | Kameralar | Bu repoda |
|---|---|---|
| A | 1–4 | — |
| B | 5–8 | aktivite tanıma; tek kamera GT'li `B_s01–03` sekansları (kalibrasyon yok) |
| C | 9–12 | — |
| D | 13–16 | çok kameralı takip: kalibre `D_s01–03` (kameralar arası GT'li), `D_r01–05`, `D_k01–04` |
| E | 17–20 | aktivite tanıma (`scenes/activity/annotations.json`'da görüş dönemi başına masa / kasa / kuyruk) |
| F | 21–24 | — |

## Dizin yapısı

```
cafe/                      bütün kod (Python paketi)
  config.py                ayarlar ve bütün yollar; takip ve aktivite için ayrı model / ayar profilleri
  dataset.py               Cafe_Dataset.zip dosya adları, GT ölçeği
  tracking/                tek kamera: YOLO pose tespiti, OSNet ReID, Deep OC-SORT + Relinker, duruş LSTM'i,
                           bölgeler (zones.py), tek kamera çalıştırma (run.py),
                           deepocsort.yaml (çok kamera) ve deepocsort_activity.yaml (aktivite)
  multicam/                çok kameralı takip: run.py, world_tracking.py (canlı ortak kimlik), tracklet_ids.py
                           (çevrimdışı kimlik: kanıt, kısıtlar, GAEC kümeleme), pair_llr.py (etiketsiz kenar
                           ağırlıkları), qa.py (etiketsiz öz-tutarlılık), offline_ids.py (eski düzeltme), geometry.py,
                           camera_model.py, lens.py, table_stats.py, pair_model.json
  activity/                aktivite tanıma: model.py (GroupNet), prep/ (veri hazırlama), features/ (özellik,
                           pencere), grouping/ (masa ve kuyruk kuralları, uçtan uca test, video)
  training/                eğitim scriptleri: groupnet.py, posture_lstm/, reid/
  tools/                   kalibrasyon, bölge çizme (zone_tool, table_tool, activity_zones/), sekans ve kesit üretme,
                           değerlendirme / tanılama, tanıtım videosu
scenes/                    elle hazırlanan mekân geometrisi (git'te)
  activity/                annotations.json (kamera 5-8 ve 17-20, görüş dönemi başına masa / kasa / kuyruk),
                           mirrors.json (ayna çokgenleri)
  D/, B/                   <sekans>/camXX/zones.json (çok kameralı sekansların bölgeleri); D'de ayrıca cameras.json
                           (kamera modelleri), cameras_rot.json (dönme inceltmesi), tables.json (ortak masa no),
                           table_corners.json, transfer.json; kalibre edilen D_s01'de landmarks.json, lens_vp.json,
                           people_bridge.json
labels/                    elle etiketler (git'te): posture/ (oturuyor / ayakta kırpıntıları), indiv_sample.json,
                           splits/ (aktivite alt kümesi ve train / val / test)
data/                      cafe_rt/ (sekanslar: GT ve clip_map git'te, kareler git dışı; bkz. data/cafe_rt/README.md),
                           clips/ (D_r kesitlerinin clip_map'i), activity/, posture_lstm/, reid_crops/ (git dışı)
models/                    kullanılan bütün ağırlıklar (git dışı)
runs/                      eğitim çıktıları (git dışı): activity/, posture_lstm/
outputs/                   videolar ve sonuçlar (git dışı)
tests/                     birim testleri
docs/                      aktivite tanıma ve çok kameralı takip belgeleri
```

## Akış

Her kamerada, her karede:

1. **Poz tespiti** — YOLO26s-pose (Café görüntülerinde ince ayarlı): kutu ve 17 keypoint.
2. **Görünüş vektörü** — OSNet, 512 boyutlu birim vektör.
3. **Yerel takip** — Deep OC-SORT (boxmot 26.0.0) ve `Relinker`.
4. **Duruş** — izin son 15 karesi (3 sn) LSTM'e (57 özellik → LSTM 32 → 16 → 2 sınıf) verilir; histerezis ve kasa
   önü kuralıyla yumuşatılır.
5. **Bölgeler** — masa ataması, kasa / sıra bölgesi (`scenes/<mekân>/<seq>/camXX/zones.json`). Kareleri çoğunlukla
   personel bölgesinde geçen iz personel sayılır; oran düşerse (kasaya uğrayıp masaya oturan müşteri) personel
   olmaktan çıkar.

İki pipeline aynı takip kodunu farklı model ve ayarlarla kullanır (`cafe/config.py`):

| | Çok kameralı takip | Aktivite tanıma |
|---|---|---|
| Poz | `yolo26s_pose_ft.pt` (`POSE_MODEL`) | `yolo_26s_pose_ft_nonhuman.pt` (`ACTIVITY_POSE_MODEL`) |
| ReID | `osnet_ibn_x1_0_msmt17.pt` (`REID_MODEL`) | `osnet_x1_0_cafe.pt` (`ACTIVITY_REID_MODEL`) |
| Takip ayarı | `deepocsort.yaml`: Relinker kapalı (örtüşmede izi bölmek yanlış birleştirmekten iyidir; kopan izler çevrimdışı kümelemede bağlanır) | `deepocsort_activity.yaml`: Relinker açık |

Çok kameralı takipte Café ile ince ayarlı ReID kullanılmaz: Café'deki aktörler bütün mekânlarda, çoğu zaman aynı
kıyafetle çekildiğinden mekân ayrımı kişi ayrımı sağlamaz (bkz. "Bilinen sınırlamalar").

Kameralar arası:

6. **Ortak kimlik** — kişiler zemin planında metre cinsinden izlenir. Varsayılan çevrimdışı kipte kimlikler kesit
   bitince bütün kesitin kanıtıyla yerel iz düzeyinde yeniden belirlenir (`cafe/multicam/tracklet_ids.py`): farklı
   kameralardaki iki yerel iz için 3B uyum / çelişki ve ReID benzerliği, kesitin kendi verisinden GT görmeden öğrenilen
   "aynı kişi" log-oranına çevrilir (`pair_llr.py`); kesin ayrılık kısıtları ve zamansal kenarlarla izler GAEC ile
   kişilere kümelenir. `--online` kipinde `world_tracking.py` kimliği canlı verir. Ayrıntı: [docs/multicam.md](docs/multicam.md).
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
| `yolo26s_pose_ft.pt` | poz tespiti: takip, çok kameralı takip, duruş LSTM verisi |
| `osnet_ibn_x1_0_msmt17.pt` | ReID: takip ve çok kameralı takip |
| `posture_lstm.pt` | duruş LSTM'i |
| `yolo_26s_pose_ft_nonhuman.pt` | poz tespiti: aktivite tanıma (kişi skoru başı insan olmayan nesneleri bastıracak şekilde yeniden eğitildi; kutu ve keypoint başları `yolo26s_pose_ft.pt` ile aynı) |
| `osnet_x1_0_cafe.pt` | ReID: aktivite tanıma (`cafe/training/reid` çıktısı) |
| `groupnet.pt` | aktivite modeli (GroupNet; eğitim çıktısı `runs/activity/group_other_s0/best.pt`) |
| `best_table_seg.pt` | kodda kullanılmıyor |

**Kareler** repoda değildir; `Cafe_Dataset.zip`'ten üretilir:

```
python -m cafe.tools.rebuild_sequence --seq D_k01 --zip <Cafe_Dataset.zip yolu>
```

## Kullanım

Komutlar repo kökünden çalışır. Aktivite tanıma komutları: [docs/activity.md](docs/activity.md).

Çok kameralı takip (2–4 kamera):

```
python -m cafe.multicam.run --seq D_k01 --cams 15 16
python -m cafe.multicam.run --seq D_s01 --cams 13 14 15 16
```

Seçenekler: `--cameras` (özel `cameras.json`), `--tables` (özel ortak masa eşlemesi), `--videos` (veri seti yerine
kamera başına video), `--reid` / `--xcam-reid` (başka OSNet ağırlığı), `--tag` (çıktı adına ek), `--online` (kareleri
işlendikçe yaz), `--lag` (`--online` çıktı gecikmesi, kare), `--pair-model logistic` (GT ile öğrenilmiş eski kenar
modeli, karşılaştırma için), `--legacy-ids` (eski çevrimdışı düzeltme). Çıktı `outputs/multicam/<seq>_camXX_.../`:

| Dosya | İçerik |
|---|---|
| `paired.mp4` / `grid.mp4` | Kameralar yan yana, ortak kimlikler ve masa durumu |
| `tracks.csv` | `frame, time_sec, camera, local_id, global_id, local_table, shared_table, status, posture, zone, x1..y2` |
| `run.json` | Ayarlar, bağ kopmaları, birleşmeler, kimlik yöntemi ve kümeleme raporu, `qa` |
| `qa.json` | Etiketsiz öz-tutarlılık metrikleri (`cafe/multicam/qa.py`; bkz. [docs/multicam.md](docs/multicam.md)) |
| `evidence.npz` + `evidence_meta.json` | Çevrimdışı kipin kanıtı; `cafe.tools.replay_ids` kimlik adımını bununla GPU'suz yeniden çalıştırır |
| `stats/` | `masalar.csv`, `oturuslar.csv`, `donemler.csv`, `kuyruk.csv`, `ozet.md` |

Tek kamera:

```
python -m cafe.tracking.run --seq D_s01 --cam 13
python -m cafe.tracking.run --video kayit.mp4 --zones kamera.json
```

Senkron kesit üretme (mekânın bütün kameralarında kaydı olan ardışık kliplerden, kamera başına mp4):
`python -m cafe.tools.make_clips --zip <Cafe_Dataset.zip> --cams 13 14 15 16 --name D_r --count 1`.
Yeni bir video kesiti (aynı mekân, yalnız dönmüş kameralar): `python -m cafe.tools.run_clip --input <klasör> --name <ad>`.

Tanıtım videosu (yüzler bulanık; kamera yerleşimi ve anlatım metinleri `D_k01` sahnesine sabitlenmiştir):

```
python -m cafe.tools.make_demo --run outputs/multicam/D_k01_cam15_cam16 --seq D_k01 --out demo.mp4
```

Değerlendirme ve tanılama:
- `python -m cafe.tools.eval_mot --dir <çıktı>` — tek kamera takip (IDF1 / MOTA / IDSW, `gt_fixed.txt`).
- `python -m cafe.tools.eval_xcam <çıktı> ... [--verbose]` — kameralar arası kimlik (GT: `data/cafe_rt/sequences/D_s0X/xcam_gt.json`).
- `python -m cafe.tools.replay_ids <çıktı> ...` — kimlik adımını kaydedilmiş kanıttan yeniden çalıştırır ve ölçer
  (`--set ADI=değer` ile ablasyon, `--save` / `--compare` ile karşılaştırma).
- `python -m cafe.tools.eval_global <çıktı> ...` — kamera başına MOT + ortak kimlik özeti.
- `python -m cafe.tools.id_changes <çıktı>` — ortak kimlik değişimlerini sınıflandırır.
- `python -m cafe.tools.diag_idsw` — tek kamera IDSW nedenleri.
- `python -m cafe.tools.fit_pair_model <D_s çıktıları> --write` — eski lojistik kenar modelini yeniden öğrenir (GT gerekir).

## Bölgeler

- `cafe/tools/zone_tool.py` — kamera başına masa, kasa, personel, sıra ve ayna çokgenleri (tarayıcıda, 127.0.0.1:8780).
- `cafe/tools/table_tool.py` — masaları dört kamerada köşe köşe, aynı numarayla çizme; `cafe/tools/apply_table_corners.py`
  köşe dosyasını `zones.json` ve `scenes/<mekân>/<seq>/tables.json` dosyalarına yazar. `cafe/tools/seed_table_corners.py` başka
  sekansın köşelerini taşıyarak başlangıç verir.
- `cafe/tools/match_tables.py --seq D_s02 --reference D_s01` — masaları her kamerada ayrı sırayla çizilmiş bir sekansın
  `tables.json` dosyasını masa merkezlerini referansla eşleyerek üretir; `--geometry` ile referans gerekmez (masa
  çokgenleri kalibrasyonla masa üstü yüksekliğinde zemin planına izdüşürülüp konuma göre eşlenir). Masa numaraları
  kameralar arasında tutarlı olmazsa aynı masada oturan kişi kameralar arasında eşlenemez; `cafe.multicam.run`
  aynı ortak numaralı masalar zeminde 0,8 m'den ayrık düşüyorsa uyarır (`run.json` → `table_conflicts`).
- `cafe/tools/activity_zones/` — aktivite tanımanın görüş dönemi başına masa / kasa / kuyruk çizimi
  (`scenes/activity/annotations.json`).

## Kalibrasyon

1. `cafe/tools/calib_assist.py background` — insansız arka plan görüntüleri.
2. `cafe/tools/calib_lines.py` — kaçış noktalarından lens katsayısı ve odak (`scenes/<mekân>/<seq>/lens_vp.json`).
3. `cafe/tools/landmark_tool.py` — dört kamerada adlandırılmış noktalar ve çizgiler (`scenes/<mekân>/<seq>/landmarks.json`).
4. `cafe/tools/bundle_calib.py` — demet ayarlaması (`scenes/<mekân>/<seq>/cameras.json`).
5. `cafe/tools/validate_calib.py` — birini dışarıda bırakma, etiketli kişilerle zemin tutarlılığı, bootstrap.
6. `cafe/tools/calib_assist.py seqreg` + `cafe/tools/transfer_seq.py` — kameraları yalnız dönmüş bir sekansa kalibrasyonu ve
   bölgeleri taşır.
7. `cafe/tools/calib_check.py <çıktı>` — etiketsiz denetim: GT'siz seçilen aynı kişi çiftlerinin eklem noktalarının kamera
   çifti başına reprojeksiyon hatası (piksel); kapı medyan < 8 px, p90 < 18 px (1080p).
8. `cafe/tools/refine_rotation.py <çıktı>` — kapıdan kalan çiftler için kamera başına dönme inceltmesi (merkez, odak ve
   lens sabit); kazanç varsa `cameras_rot.json` yazar (`cafe.multicam.run --cameras scenes/<mekân>/<seq>/cameras_rot.json`).

## Modellerin eğitimi

Duruş LSTM'i (etiketler `labels/posture/` altındaki elle gözden geçirilmiş örneklerden ve Cafe_Dataset eylem
sınıflarından):

```
python -m cafe.training.posture_lstm.build_tracks --split train --zip <Cafe_Dataset.zip yolu>
python -m cafe.training.posture_lstm.build_tracks --split eval --zip <Cafe_Dataset.zip yolu>
python -m cafe.training.posture_lstm.train
python -m cafe.training.posture_lstm.evaluate
```

Duruş LSTM'inin eğitim kameraları 1–4, 9–12, 17–20 ve 21–24'tür; E mekânı (17–20) eğitimde görülmüştür.

ReID ince ayarı (değerlendirme mekânları D ve B eğitime girmez; ama aynı aktörler bütün mekânlarda olduğundan kişi
ayrımı sağlanmaz; çıktı yalnız aktivite tanımada kullanılır):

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
  değiştirebilir. Ortak kimlik bunların bir kısmını düzeltir, tamamını değil (bkz. [docs/multicam.md](docs/multicam.md)).
- cam13 / cam14 kalibrasyonu cam15 / cam16'ya göre zayıftır (`cafe/tools/calib_check.py`); dönme inceltmesi bunu büyük
  ölçüde gideriyor ama kimlik doğruluğuna ölçülebilir katkısı olmadı.
- Kameralar arası kimlik GT'si yalnız D_s01–03'te var; öbür kesitlerde kimlik doğruluğu yalnız etiketsiz
  öz-tutarlılık metrikleriyle (`cafe/multicam/qa.py`) izlenebilir. Kimlik adımının birkaç ölçek sabiti (`pair_llr.BIAS`,
  zamansal kenar ve kısa düğüm eşikleri) D_s01–02'de ayarlandı.
- Masa doluluğu için GT yoktur.
- Café veri setinde aynı aktörler bütün mekânlarda (çoğu zaman aynı kıyafetle) yer alır. D mekânındaki kişiler, kafe
  verisi görmemiş bir modelle eğitim mekânlarında arandığında büyük çoğunluğu bulunur. Bu yüzden Café verisiyle
  eğitilen ReID (ve ince ayarlı poz modeli) D üzerinde iyimser sonuç verir; çok kameralı takip bu yüzden yalnız MSMT17
  ile eğitilmiş ReID kullanır.
