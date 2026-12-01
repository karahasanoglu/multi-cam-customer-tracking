# Çok Kameralı Kafe Müşteri Takibi

Kafedeki sabit kameralardan kişileri tespit eder, her kamerada takip eder, oturup oturmadığını belirler ve
kameralar arasında aynı kişiye aynı ortak kimliği (`G`) verir. Bu bilgilerden masa doluluğu, kişi başına oturma
süresi ve sırada bekleme süresi çıkarılır. Veri: Cafe_Dataset'ten üretilen `cafe_rt` alt kümesi (`data/cafe_rt/`).

## Akış

Her kamerada, her karede:

1. **Poz tespiti** — `yolo26s_pose_ft.pt` (Café görüntülerinde ince ayarlı YOLO26s-pose): kutu ve 17 keypoint.
2. **Görünüş vektörü** — OSNet x1_0 (`osnet_x1_0_cafe.pt`), 512 boyutlu birim vektör.
3. **Yerel takip** — Deep OC-SORT (boxmot 26.0.0) ve `Relinker` (yeni izi yakında kaybolmuş izle görünüşe göre
   bağlar). Ayarlar: `configs/deepocsort.yaml`.
4. **Duruş** — izin son 15 karesi (3 sn) LSTM'e (57 özellik → LSTM 32 → 16 → 2 sınıf) verilir; histerezis ve kasa
   önü kuralıyla yumuşatılır.
5. **Bölgeler** — masa ataması, kasa / sıra bölgesi (`zones.json`).

Kameralar arası:

6. **Ortak kimlik** (`src/world_tracking.py`) — kişiler zemin planında metre cinsinden izlenir. Bir gözlem, başka
   kamerada görülen bir izle eklem noktalarının üçgenlemesi tutarlıysa (oturanlar için aynı masa) ya da tek kameradan
   kestirilen konumu ve görünüşü uyuyorsa o ize bağlanır. Görüşlerinin çoğu tutarlı olan iki iz birleşir; bir yerel
   ID başka birine geçtiğinde (sıçrama, kalkış, uzun süreli çelişki) bağ koparılır; sıradan çıkan kişilerin
   kimlikleri sıraya girmeden önceki görünüşlerine göre düzeltilir.
7. **İstatistik** (`src/table_stats.py`) — masa dolu / boş dönemleri, kişi başına oturuşlar, sırada bekleme.
   Kişinin duruşu onu gören kameraların çoğunluğuyla belirlenir.

Kamera modelleri (`configs/<mekân>/<seq>/cameras.json`) tek parametreli bölme lens modeli ve demet ayarlamasıyla kalibre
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

**Modeller** repoda değildir (Drive'da). Şu yerlere konur:

| Dosya | Yer |
|---|---|
| `yolo26s_pose_ft.pt` | `models/` |
| `osnet_x1_0_cafe.pt` | `models/` |
| `best.pt` (duruş LSTM'i) | `posture_lstm/runs/lstm_32-16-2/` |

**Kareler** repoda değildir; `Cafe_Dataset.zip`'ten üretilir:

```
python tools/rebuild_sequence.py --seq E_k01 --zip <Cafe_Dataset.zip yolu>
```

## Kullanım

Çok kameralı takip (2–4 kamera):

```
python src/run_multicam.py --seq E_k01 --cams 15 16
python src/run_multicam.py --seq E_s01 --cams 13 14 15 16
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
python src/run_pose_tracking_lstm.py --seq E_s01 --cam 13
python src/run_pose_tracking_lstm.py --video kayit.mp4 --zones kamera.json
```

Yeni bir video kesiti (aynı mekân, yalnız dönmüş kameralar): `python tools/run_clip.py --input <klasör> --name <ad>`.

Tanıtım videosu (yüzler bulanık):

```
python tools/make_demo.py --run outputs/multicam/E_k01_cam15_cam16 --seq E_k01 --out demo.mp4
```

Tek kamera takip değerlendirmesi (IDF1 / MOTA / IDSW, `gt_fixed.txt`): `python tools/eval_mot.py --dir <çıktı klasörü>`.

## Bölgeler

- `tools/zone_tool.py` — kamera başına masa, kasa, personel, sıra ve ayna çokgenleri (tarayıcıda, 127.0.0.1:8780).
- `tools/table_tool.py` — masaları dört kamerada köşe köşe, aynı numarayla çizme; `tools/apply_table_corners.py`
  köşe dosyasını `zones.json` ve `configs/<mekân>/<seq>/tables.json` dosyalarına yazar. `tools/seed_table_corners.py` başka
  sekansın köşelerini taşıyarak başlangıç verir.

## Kalibrasyon

1. `tools/calib_assist.py background` — insansız arka plan görüntüleri.
2. `tools/calib_lines.py` — kaçış noktalarından lens katsayısı ve odak (`configs/<mekân>/<seq>/lens_vp.json`).
3. `tools/landmark_tool.py` — dört kamerada adlandırılmış noktalar ve çizgiler (`configs/<mekân>/<seq>/landmarks.json`;
   rehber: `docs/landmark_rehberi.md`).
4. `tools/bundle_calib.py` — demet ayarlaması (`configs/<mekân>/<seq>/cameras.json`).
5. `tools/validate_calib.py` — birini dışarıda bırakma, etiketli kişilerle zemin tutarlılığı, bootstrap.
6. `tools/calib_assist.py seqreg` + `tools/transfer_seq.py` — kameraları yalnız dönmüş bir sekansa kalibrasyonu ve
   bölgeleri taşır.

## Modellerin eğitimi

Duruş LSTM'i (etiketler `posture_cls/` altındaki elle gözden geçirilmiş örneklerden ve Cafe_Dataset eylem
sınıflarından):

```
python posture_lstm/build_tracks.py --split train --zip <Cafe_Dataset.zip yolu>
python posture_lstm/build_tracks.py --split eval --zip <Cafe_Dataset.zip yolu>
python posture_lstm/train.py
python posture_lstm/evaluate.py
```

ReID (değerlendirme mekânları E ve F eğitime girmez):

```
python reid/make_crops.py --zip <Cafe_Dataset.zip yolu>
python reid/train.py
```

## Testler

```
python -m unittest discover -s tests
```

## Dizin yapısı

```
src/
  run_multicam.py        çok kameralı takip
  run_pose_tracking_lstm.py  tek kamera takip, kamera başına adım
  world_tracking.py      kameralar arası ortak kimlik
  table_stats.py         masa ve kuyruk istatistikleri
  common.py              kaynak okuma, tespit, Deep OC-SORT, sahne (masa, personel)
  reid.py                OSNet vektörleri ve Relinker
  lstm_posture.py        iz bazlı duruş
  rig.py, camera_model.py, lens.py   kamera modelleri
  zones.py, draw.py, runtime_io.py, config.py
configs/
  deepocsort.yaml        tracker ve Relinker ayarları
  <mekân>/<sekans>/      cameras.json (kamera modelleri), tables.json (ortak masa no), table_corners.json,
                         transfer.json (referans sekansa göre dönme); kalibre edilen sekansta ayrıca
                         landmarks.json, lens_vp.json, people_bridge.json
tools/                   kalibrasyon, bölge çizme, sekans üretme, değerlendirme, tanıtım videosu
posture_lstm/            duruş LSTM'i: model, veri üretimi, eğitim, değerlendirme
posture_cls/             elle etiketlenmiş oturuyor / ayakta örnekleri (samples.csv)
reid/                    ReID kırpıntı üretimi ve OSNet ince ayarı
tests/                   birim testleri
data/cafe_rt/            değerlendirme verisi (bkz. data/cafe_rt/README.md)
```

## Bilinen sınırlamalar

- Yerel takipçi, biri oturan birinin önünden geçerken ya da sırada insanlar birbirini kapatırken yerel ID'yi
  değiştirebilir. Ortak kimlik bunların bir kısmını düzeltir (kalkış, sıçrama, sıra çıkışı), tamamını değil.
- cam13 / cam14 kalibrasyonu cam15 / cam16'ya göre zayıftır; bu kamera çiftleri arasında eşleşme daha düşüktür.
- Kameralar arası doğru kimlik etiketi olmadığından ortak kimlik doğruluğu yalnız yaklaşık ölçülebilir.
- Masa doluluğu için GT yoktur.
