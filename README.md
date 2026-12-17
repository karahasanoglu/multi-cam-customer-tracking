# Kafe Müşteri Takibi: Çok Kameralı Takip ve Grup Aktivitesi

Bir kafedeki dört sabit kameradan kişileri tespit eder ve izler. Bunun üstüne:
- kameralar arasında aynı kişiye aynı ortak kimliği (`G`) verir;
- masa doluluğunu, oturma ve sırada bekleme sürelerini çıkarır;
- masa gruplarının aktivitesini tahmin eder (Working / Eating / Fighting / Queueing / Other).

Sonuçlar bir dashboard'da gösterilir. Belgeler:
- kimlik yöntemi ve ölçümleri: [docs/multicam.md](docs/multicam.md)
- aktivite modelinin mimarisi: [docs/activity_architecture.md](docs/activity_architecture.md)
- canlı işlemenin durumu ve açık sorunu: [docs/live.md](docs/live.md)

Bütün kod `cafe/` paketindedir ve repo kökünden `python -m cafe.<modül>` ile çalışır. Yollar ve ayarlar tek yerde:
`cafe/config.py`.

## Mekânlar ve kesitler

Mekân harfleri Cafe_Dataset'teki kamera klasörlerinin sırasına göredir. Dashboard kesitleri
`cafe/dashboard/clips.json`'dadır, mekân başına iki kesit:

| Mekân | Kameralar | Dashboard kesitleri |
|---|---|---|
| A | 1–4 | A_s01, A_s02 |
| B | 5–8 | B_s04, B_s05 |
| C | 9–12 | C_s01, C_s02 |
| D | 13–16 | D_s02, D_s03 |
| E | 17–20 | E_s02, E_s03 |
| F | 21–24 | kullanılmıyor (yalnız bölgeler var, kalibrasyon yok) |

## Kalibrasyon ve geometri (scenes/)

Her kesitin geometrisi `scenes/<mekân>/<kesit>/` altındadır ve git'tedir:

| Dosya | İçerik |
|---|---|
| `cameras.json` | Kamera modelleri, metre cinsinden: kamera başına odak `f`, lens katsayısı `k` (tek parametreli bölme modeli), dönme `R`, merkez `C`, görüntü boyutu. İzdüşüm `P = K [R | -R C]`; zemin düzlemi z = 0 olduğundan `P`'nin 1., 2. ve 4. sütunları görüntü ile zemin planı arasındaki homografidir (`source`: kalibrasyonun alındığı kesit) |
| `cameras_rot.json` | Dönme inceltmesi uygulanmış kamera modelleri (varsa) |
| `tables.json` | Kameraların yerel masa numaralarının ortak masa numaralarına eşlemesi |
| `landmarks.json` | Kalibrasyonda kullanılan adlandırılmış zemin noktaları ve çizgiler (kalibre edilen kesitlerde) |
| `lens_vp.json` | Kaçış noktalarından lens katsayısı ve odak taraması |
| `transfer.json` | Kalibrasyonun başka bir kesitten taşındığı kesitlerde kamera başına görüntü homografisi (bu kesit → referans kesit) |
| `camXX/zones.json` | Kamera başına masa, kasa, sıra, personel ve ayna çokgenleri (piksel) |
| `scenes/<mekân>/staff.json` | Personel kaydı: kişi başına görünüş örnekleri ve eşik |

Kamera modellerini yükleme ve izdüşüm: `cafe/multicam/camera_model.py` (`load_sequence_rig`), lens:
`cafe/multicam/lens.py`, geometri: `cafe/multicam/geometry.py`.

Kalibrasyon araçları (yeni bir mekân için):

1. `python -m cafe.tools.calib_assist background`: insansız arka plan görüntüleri.
2. `python -m cafe.tools.calib_lines`: kaçış noktalarından lens katsayısı ve odak (`lens_vp.json`).
3. `python -m cafe.tools.landmark_tool`: dört kamerada adlandırılmış noktalar ve çizgiler, tarayıcıda (`landmarks.json`).
4. `python -m cafe.tools.bundle_calib`: demet ayarlaması (`cameras.json`).
5. `python -m cafe.tools.validate_calib`: birini dışarıda bırakma, zemin tutarlılığı, bootstrap.
6. `python -m cafe.tools.calib_assist seqreg` + `python -m cafe.tools.transfer_seq`: kameraları yalnız dönmüş bir
   kesite kalibrasyonu ve bölgeleri taşır.
7. `python -m cafe.tools.calib_check <çıktı>`: etiketsiz denetim; aynı kişinin eklem noktalarının kamera çifti başına
   reprojeksiyon hatası. Kapı: medyan < 8 px, p90 < 18 px (1080p).
8. `python -m cafe.tools.refine_rotation <çıktı>`: kapıdan kalan çiftler için dönme inceltmesi (`cameras_rot.json`).

Bölge ve masa araçları:
- `cafe.tools.zone_tool`: kamera başına masa, kasa, personel, sıra ve ayna çokgenleri (tarayıcıda).
- `cafe.tools.table_tool` + `cafe.tools.apply_table_corners`: masaları dört kamerada aynı numarayla çizme ve
  `zones.json` / `tables.json`'a yazma; `cafe.tools.seed_table_corners` başka kesitin köşelerini başlangıç olarak taşır.
- `cafe.tools.match_tables --seq <kesit> --geometry`: masa numaralarını kalibrasyonla zemin planında eşler.
- `cafe.tools.staff_tool`: personel kaydını (`staff.json`) hazırlar.

## Akış

Her kamerada, her karede:

1. **Poz tespiti:** YOLO26s-pose (Café görüntülerinde ince ayarlı, insan olmayan nesneleri bastıran kişi skoru başı).
2. **Görünüş vektörü:** OSNet-IBN (MSMT17), 512 boyutlu birim vektör.
3. **Yerel takip:** Deep OC-SORT (boxmot 26.0.0).
4. **Duruş:** izin son 3 sn'si LSTM'e verilir (oturuyor / ayakta); histerezis ve kasa önü kuralıyla yumuşatılır.
5. **Bölgeler:** masa ataması, kasa / sıra / personel bölgesi (`zones.json`).

Kameralar arası:

6. **Ortak kimlik:** kesit bitince yerel izler bütün kesitin kanıtıyla kişilere kümelenir
   (`cafe/multicam/tracklet_ids.py`): 3B uyum / çelişki ve ReID benzerliği, kesitin kendi verisinden etiketsiz
   öğrenilen "aynı kişi" log-oranına çevrilir (`pair_llr.py`), kesin ayrılık kısıtlarıyla GAEC kümelemesi yapılır.
   Personel kayıttan ya da kasa arkası oranından bulunur ve tek kimlikte birleştirilir (`staff.py`).
7. **İstatistik:** masa dolu / boş dönemleri, oturuşlar, sırada bekleme (`table_stats.py`).
8. **Grup aktivitesi:** GroupNet ile masa grupları (`cafe/multicam/activity.py`, `cafe/activity/`).

## Kurulum

Python 3.11 ve CUDA destekli bir GPU önerilir.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install boxmot==26.0.0 --no-deps
```

boxmot bağımlılıklarıyla kurulursa opencv sürümünü düşürür; bu yüzden `--no-deps` ile kurulur.

**Modeller** repoda değildir; `models/` altına konur:

| Dosya | Ne |
|---|---|
| `yolo_26s_pose_ft_nonhuman.pt` | poz tespiti |
| `osnet_ibn_x1_0_msmt17.pt` | ReID |
| `posture_lstm.pt` | duruş LSTM'i |
| `groupnet.pt` | grup aktivitesi modeli |

**Kareler** repoda değildir; `Cafe_Dataset.zip`'ten üretilir (`clip_map.csv` repodadır):

```
python -m cafe.tools.rebuild_sequence --seq E_s02 --zip <Cafe_Dataset.zip yolu>
```

## Kullanım

Dashboard kesitlerinin sonuçlarını üretmek (takip, kimlik, istatistik, aktivite, video, dashboard verisi):

```
python -m cafe.dashboard.prepare                     # bütün kesitler
python -m cafe.dashboard.prepare --seqs A_s01 E_s03  # seçilenler
python -m cafe.dashboard.prepare --build-only        # yalnız dashboard verisi
```

Dashboard:

```
python -m cafe.dashboard.serve     # http://localhost:8800
```

Kesit seçilince sonuç videosu (`activity.mp4`) ile masa, sıra, kişi listesi ve kat planı eşzamanlı gösterilir.
Canlı İzleme sayfası şimdilik kapalıdır, `?live=1` ile açılır; bkz. [docs/live.md](docs/live.md).

Çok kameralı takibi tek başına çalıştırmak:

```
python -m cafe.multicam.run --seq E_s02 --cams 17 18 19 20 --tag deneme
```

Seçenekler: `--cameras` (özel `cameras.json`), `--tables`, `--videos` (veri seti yerine kamera başına video), `--reid`,
`--tag`, `--online` (çevrimiçi kimlik, kareleri işlendikçe yaz), `--lag`. Çıktı `outputs/multicam/<kesit>_camXX_..._<tag>/`:

| Dosya | İçerik |
|---|---|
| `grid.mp4` | Dört kamera, ortak kimlikler ve masa durumu |
| `activity.mp4` | Sunum videosu: masa numaraları, dolu / boş, grup aktivitesi, personel |
| `tracks.csv` | `frame, time_sec, camera, local_id, global_id, local_table, shared_table, status, posture, zone, x1..y2` |
| `activity.csv`, `activity_stats.json` | Kişi ve masa başına aktivite |
| `run.json`, `qa.json` | Ayarlar, kimlik raporu, etiketsiz öz-tutarlılık metrikleri |
| `evidence.npz` + `evidence_meta.json`, `keypoints.npz` | Kimlik adımının kanıtı, keypoint'ler |
| `stats/` | `masalar.csv`, `oturuslar.csv`, `donemler.csv`, `kuyruk.csv`, `ozet.md` |

Yeni bir video kesiti (aynı mekân, yalnız dönmüş kameralar): `python -m cafe.tools.run_clip --input <klasör> --name <ad>`.

## Dizin yapısı

```
cafe/
  config.py        ayarlar ve bütün yollar
  tracking/        tek kamera: poz, ReID, Deep OC-SORT, duruş LSTM'i, bölgeler
  multicam/        çok kameralı takip (run.py), kimlik (tracklet_ids.py, pair_llr.py, world_tracking.py),
                   kalibrasyon modeli (camera_model.py, lens.py, geometry.py), personel (staff.py),
                   istatistik (table_stats.py), aktivite ve sunum videosu (activity.py, overlay.py), qa.py
  activity/        GroupNet (model.py), özellikler ve pencereler (features/), model yükleme (grouping/common.py)
  dashboard/       prepare.py (sonuç üretimi), build.py (dashboard verisi), serve.py (sunucu), static/ (arayüz),
                   plan.py (kat planı), live.py + live_ids.py (canlı işleme, şimdilik kapalı)
  tools/           kalibrasyon, bölge / masa / personel araçları, kesit üretme
scenes/            mekân ve kesit geometrisi (kalibrasyon, masalar, bölgeler, personel)
data/cafe_rt/      kesitler: clip_map.csv ve GT git'te, kareler git dışı
models/            ağırlıklar (git dışı)
outputs/           sonuçlar (git dışı)
tests/             birim testleri
docs/              belgeler
```

## Testler

```
python -m unittest discover -s tests
```

## Bilinen sınırlamalar

- Yerel takipçi, biri oturan birinin önünden geçerken yerel izi değiştirebilir. Çevrimdışı kimlik adımı bunların
  çoğunu düzeltir; canlıda düzeltme sınırlı (bkz. [docs/live.md](docs/live.md)).
- Dataset kesitleri ~7 sn'lik kliplerin art arda eklenmesidir; her klip geçişinde görüntü ~1 sn geri sarar.
- Kameralar arası kimlik GT'si yalnız D_s01–03'te var; öbür kesitlerde kimlik doğruluğu etiketsiz öz-tutarlılık
  metrikleriyle (`cafe/multicam/qa.py`) izlenebilir.
- Masa doluluğu için GT yoktur.
- Café veri setinde aynı aktörler bütün mekânlarda yer alır; bu yüzden çok kameralı takip yalnız MSMT17 ile eğitilmiş
  ReID kullanır.
