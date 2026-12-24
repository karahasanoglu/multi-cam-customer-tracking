# Kafe Müşteri Takibi: Çok Kameralı Takip ve Grup Aktivitesi

Bir kafedeki dört sabit kameranın görüntüsünden:
- kişileri tespit eder, izler ve bütün kameralarda aynı kişiye aynı numarayı verir;
- masaların doluluğunu, oturma ve sırada bekleme sürelerini çıkarır;
- masa gruplarının aktivitesini tahmin eder (Working / Eating / Fighting / Queueing / Other).

Sonuçlar tarayıcıda, canlı bir dashboard'da gösterilir.

| Belge | İçerik |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Sistem, servisler, pipeline, aktivite modeli ve bütün model sonuçları |
| [docs/live.md](docs/live.md) | Canlı kimlik takibinin kuralları, denenenler, ölçümler |
| [docs/multicam.md](docs/multicam.md) | Çevrimdışı ortak kimlik yöntemi |
| [docs/activity_architecture.md](docs/activity_architecture.md) | GroupNet'in ayrıntılı mimarisi |
| [TEST_RESULTS.md](TEST_RESULTS.md) | Birim, sistem ve stres testlerinin sonuçları |
| [data/cafe_rt/README.md](data/cafe_rt/README.md) | Kesit klasörlerinin biçimi |

## 1. Kurulum

Python 3.11, CUDA destekli bir GPU ve PATH'te `ffmpeg` gerekir.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install boxmot==26.0.0 --no-deps
```

boxmot bağımlılıklarıyla kurulursa opencv sürümünü düşürür; bu yüzden `--no-deps` ile kurulur.

Model ağırlıkları repoda değildir (yaklaşık 68 MB). Paylaşılan Drive'dan indirilip `models/` altına konur:

| Dosya | Ne için |
|---|---|
| `pose_yolo26s.pt` | Kişi ve poz tespiti |
| `reid_osnet_ibn_x1_0.pt` | Görünüş vektörü (ReID) |
| `posture_lstm.pt` | Oturuyor / ayakta |
| `activity_groupnet.pt` | Grup aktivitesi |
| `live_tracker/{camera,person,merge}_{A,B,C,E,F,all}.joblib` | Canlı numara takibinin küçük karar modelleri: `camera` kutuyu kameradaki ize, `person` izi doğru kişiye bağlar, `merge` iki numaranın aynı kişi olup olmadığına karar verir. Harfli dosya, o mekân dışarıda bırakılarak eğitilmiştir; mekânın dosyası yoksa `all` kullanılır |
| `best_table_seg.pt` | Masa segmentasyonu; çalışan sistem kullanmaz |

## 2. Çalıştırma

Bütün komutlar repo kökünden verilir.

### Dashboard ve canlı analiz

```
python -m cafe.dashboard.serve
```

Tarayıcıda `http://localhost:8800` açılır, **Live** sayfasında klip seçilip analiz başlatılır. Bu tek komut yeterlidir:
analiz servisi (GPU'yu kullanan ayrı süreç) ilk analizde kendiliğinden başlar, dashboard kapanınca kapanır.

- Başka port: `--port 8801`.
- Biten ya da yarıda durdurulan oturum (en az 10 sn) `outputs/dashboard/sessions/` altına kaydedilir ve diğer sayfalarda
  görünür. **Dashboard her açıldığında önceki oturumlar silinir.**

### Çevrimdışı işler

```
python -m cafe.offline.prepare --seqs A_s01 C_s03           # takip + kimlik + istatistik + aktivite + video
python -m cafe.offline.run --seq C_s02 --cams 17 18 19 20   # yalnız çok kameralı takip
python -m cafe.offline.activity --run outputs/multicam/<çıktı>
python -m cafe.offline.table_stats --run outputs/multicam/<çıktı>
python -m cafe.offline.single_camera --seq E_s01 --cam 13   # tek kamera
```

`prepare` klip verilmezse listedeki bütün klipleri işler. Dashboard bu sonuçları göstermez, yalnız kendi canlı oturumlarını
gösterir. Çıktılar `outputs/multicam/<klip>_camXX_..._<tag>/` altındadır:

| Dosya | İçerik |
|---|---|
| `grid.mp4`, `activity.mp4` | Dört kamera; numaralar, masalar ve aktivite |
| `tracks.csv` | Kare, kamera, yerel / ortak numara, masa, duruş, bölge, kutu |
| `activity.csv`, `activity_stats.json` | Kişi ve masa başına aktivite |
| `stats/` | `masalar.csv`, `oturuslar.csv`, `donemler.csv`, `kuyruk.csv`, `ozet.md` |
| `run.json`, `qa.json` | Ayarlar ve etiketsiz öz-tutarlılık ölçümleri |
| `evidence.npz`, `keypoints.npz` | Kimlik adımının kanıtı ve iskeletler |

## 3. Testler

```
python -m unittest discover -s tests      # birim testleri, ~10 sn, GPU ve klip gerekmez
python -m tests.system.run                # sistem ve stres testleri, ~15 dk, GPU ve klipler gerekir
```

Sistem testleri de dashboard gibi kayıtlı canlı oturumları siler. Bütün testlerin tek tek açıklaması ve ölçülen değerler:
[TEST_RESULTS.md](TEST_RESULTS.md).

Son koşu: birim testlerinde 179/179, sistem ve stres testlerinde 20/20 başarılı.

**Birim testleri**

| Dosya | Neyi sınar | Test | Sonuç |
|---|---|---|---|
| `test_bundle_calib.py` | Kamera kalibrasyonu | 7 | ✅ hepsi başarılı |
| `test_dashboard.py` | Dashboard ve oturum kaydı | 6 | ✅ hepsi başarılı |
| `test_lens.py` | Lens bozulması düzeltmesi | 6 | ✅ hepsi başarılı |
| `test_live_fixes.py` | Elle numara düzeltmeleri, personel ve sıra kuralları | 8 | ✅ hepsi başarılı |
| `test_live_ids.py` | Pencereli kimlik | 1 | ✅ hepsi başarılı |
| `test_live_tracker.py` | Canlı numara takibi | 49 | ✅ hepsi başarılı |
| `test_multicam.py` | Kameraların eşzamanlanması | 3 | ✅ hepsi başarılı |
| `test_offline_ids.py` | Çevrimdışı numara düzeltmeleri | 10 | ✅ hepsi başarılı |
| `test_pair_llr.py` | "Aynı kişi mi?" kanıtının öğrenilmesi | 10 | ✅ hepsi başarılı |
| `test_qa.py` | Etiketsiz kalite denetimi | 14 | ✅ hepsi başarılı |
| `test_rig.py` | Dört kameranın birlikte yüklenmesi | 3 | ✅ hepsi başarılı |
| `test_runtime.py` | Tek kamera akışı ve dosyalar | 13 | ✅ hepsi başarılı |
| `test_table_stats.py` | Masa ve sıra istatistikleri | 6 | ✅ hepsi başarılı |
| `test_tracklet_ids.py` | Çevrimdışı ortak kimlik | 25 | ✅ hepsi başarılı |
| `test_world_tracking.py` | Zemin planında çevrimiçi takip | 18 | ✅ hepsi başarılı |

**Sistem ve stres testleri**

| Test | Ne yapar | Sonuç |
|---|---|---|
| `api` | Olmayan klip, yanlış parametre, klasör dışına çıkma denemesi, bozuk ve çok uzun veri | ✅ başarılı |
| `clips` | Her klip başlatılır, 25 kare işlenince bir sonrakine geçilir | ✅ başarılı |
| `load` | Bir klip baştan sona işlenirken 30 istemci sürekli istek gönderir; ortasında duraklatılır | ✅ başarılı |
| `crash` | Analiz servisi zorla öldürülür; sonra 10 kez hızla başlatılıp durdurulur | ✅ başarılı |
| `long` | E_s05: 1318 kare, 4 kamera | ✅ başarılı |
| `window` | Dashboard'un kullanmadığı ikinci yöntem ve kesin sonuç adımı | ✅ başarılı |
| `offline` | Takipten sunum videosuna bütün adımlar | ✅ başarılı |

## 4. Klipler hangi klasöre konur?

Dashboard'daki 17 klip `cafe/dashboard/clips/` altındadır. **Veri setinin tamamı gerekmez:** klip klasörleri paylaşılan
Drive'dan indirilip buraya kopyalanır (toplam yaklaşık 16 GB; yalnız bir kısmı da indirilebilir, dashboard yalnız bulduğu
klipleri gösterir).

```
cafe/dashboard/clips/
  C_s02/                               klibin adı: <mekân harfi>_<ad>
    clip_map.csv                       her karenin veri setindeki klibi ve karesi
    cam17/frames/000001.jpg, 000002.jpg, ...
    cam18/frames/...                   kare i bütün kameralarda aynı andır (5 FPS, 1920x1080)
    cam19/frames/...
    cam20/frames/...
  C_s03/ ...
```

Drive'da her klip ayrı bir zip'tir. `C_s02.zip`, `cafe/dashboard/clips/` içine açılır (`cafe/dashboard/clips/C_s02/cam17/...`
oluşmalıdır). `models` klasörü zip'lenmemiştir, olduğu gibi repo kök klasörüne kopyalanır.

Kareler git'e girmez, `clip_map.csv` girer. Kopyaladıktan sonra dashboard yeniden başlatılır. **Bölgeler
ve kalibrasyon kliplerin içinde değildir, ayrıca indirilmez:** repodadır.

```
scenes/C/
  staff.json                           mekânın personel kaydı (varsa)
  C_s02/
    cameras.json                       dört kameranın kalibrasyonu
    tables.json                        kamera başına masa numarası -> ortak masa numarası
    cam17/zones.json ... cam20/zones.json    masa, kasa, sıra, personel ve ayna bölgeleri
```

Dashboard'da olmayan kesitler `data/cafe_rt/sequences/` altında, aynı biçimdedir.

**Kareleri Drive yerine veri setinden üretmek:**

```
python -m cafe.tools.rebuild_sequence --seq C_s02 --zip <Cafe_Dataset.zip yolu>
```

**Veri setinden yeni klip eklemek:**

1. Kareleri çıkar: `python -m cafe.tools.rebuild_sequence --seq C_s06 --zip <zip> --cams 17 18 19 20 --clips 201 212`
   (kareler `data/cafe_rt/sequences/C_s06` altına yazılır; klasör `cafe/dashboard/clips/` altına da taşınabilir)
2. Geometriyi hazırla: kameralar yerinden oynamadıysa aynı mekânın dosyaları kopyalanır, yalnız döndüyse
   `cafe.tools.transfer_seq` ile taşınır. Hangi aralıkta oynamadıkları [aşağıdaki tabloda](#mekânlar-kameralar-ve-klip-aralıkları).
3. Klibi [cafe/core/clips.json](cafe/core/clips.json) listesine ekle: `{"seq": "C_s06", "cams": [17, 18, 19, 20]}`.
   Dashboard'da görünmesi için bu şarttır.

**Kendi videolarını işlemek** (çevrimdışı; kalibre edilmiş bir mekân, kameraları en çok dönmüş):

```
<klasör>/cam13.mp4, cam14.mp4, cam15.mp4, cam16.mp4      (ya da cam13/video.mp4, ...)

python -m cafe.tools.run_clip --input <klasör> --name <ad> --reference E_s01
```

`data/clips/<ad>/` klasörünü `cafe.tools.make_clips` üretir (zip'ten kamera başına mp4); canlı taraf orayı okumaz.

## 5. Café veri seti

Görüntüler **Café** veri setindendir: D. Kim, Y. Song, M. Cho, S. Kwak (POSTECH), *Towards More Practical Group Activity
Detection: A New Benchmark and Model*, ECCV 2024 ([makale](https://arxiv.org/abs/2312.02878),
[proje sayfası](https://dk-kim.github.io/CAFE)).

- 6 farklı kafe, her birinde 4 sabit kamera (toplam 24); 1920×1080, yaklaşık 30 FPS.
- 10.297 klip, klip başına yaklaşık 6 sn, toplam 4 saatten uzun; klip başına 3–14 kişi, 3,5 milyon kişi kutusu.
- Altı grup aktivitesi (queueing, ordering, eating, working, fighting, taking selfie) ve gruba ait olmayan kişiler.
- Makaledeki iki bölme: mekâna göre (eğitim A, B, C, D / doğrulama E / test F) ve kameraya göre.

**Bizim kullanımımız farklıdır.** Makale 6 saniyelik klipleri tek tek, kamera kamera değerlendirir. Biz ardışık klipleri
birleştirip 1–4 dakikalık kesitler kurar, dört kamerayı birlikte ve kişileri zaman boyunca izleriz. Görüntü 5 FPS'e
indirilir. Klipler arka arkaya eklendiği için her klip geçişinde görüntü yaklaşık 1 sn geri sarar. Bu nedenle sonuçlarımız
makaledeki tablolarla doğrudan karşılaştırılamaz.

### Mekânlar, kameralar ve klip aralıkları

Mekân harfleri makaledekilerle aynıdır. Makale kamera numarası vermez; hangi kameraların hangi mekân olduğu, zip'teki klip
sayıları makalenin mekân başına klip sayılarıyla eşlenerek bulundu (altısı da tek bir mekânla eşleşiyor).

| Mekân | Kameralar | Klip sayısı (4 kamera) | Klip numaraları | Makaledeki rolü (mekân bölmesi) |
|---|---|---|---|---|
| **A** | 1–4 | 1851 | 0–462 | eğitim |
| **B** (dış mekân) | 9–12 | 1628 | 0–406 | eğitim |
| **C** | 17–20 | 1616 | 0–403 | eğitim |
| **D** | 21–24 | 1614 | 0–405 | eğitim |
| **E** | 13–16 | 1423 | 0–355 | doğrulama |
| **F** | 5–8 | 2165 | 0–541 | test |

Kesitlerin hangi klipleri kapsadığı (kalın olanlar dashboard'da):

| Mekân | Kesit: klip aralığı | Kalibrasyonun geçerli olduğu klipler |
|---|---|---|
| A | **A_s01**: 441–459, **A_s02**: 428–446, **A_s03**: 417–462, **A_s04**: 418–434 | 409–462 |
| B | **B_s01**: 261–279, B_s02: 285–303, B_s03: 305–315, B_s05: 258–270, **B_s06**: 292–304 | yaklaşık 258–304 (B_s03 ayrıca düzeltildi) |
| C | C_s01: 151–168, **C_s02**: 178–197, **C_s03**: 251–266, **C_s04**: 201–216, **C_s05**: 239–250 | ayrı ayrı 151–200, 201–250, 251–301 |
| D | D_s01: 378–386 | kalibrasyon yok, kullanılmıyor |
| E | E_s01: 23–31, **E_s02**: 324–332, **E_s03**: 130–138, **E_s04**: 151–171, **E_s05**: 315–355, **E_s06**: 77–93; yalnız kamera 15–16: E_k01: 55–76, E_k02: 160–181, E_k03: 208–229, E_k04: 260–281 | ayrı ayrı 0–49, 50–99, 100–149, 150–200, 304–355 |
| F | F_s01: 23–31, F_s02: 183–191, F_s03: 526–534, F_s04: 280–298, F_s05: 300–318, **F_s06**: 377–387, **F_s07**: 300–312 | 280–384 (kamera 6, 390'da oynamış) |

- "Geçerli" aralık, kameraların yerinden oynamadığı klipler demektir; aralık dışındaki klip için geometri yeniden hazırlanır.
- Aktivite modeli (GroupNet) yalnız **F ve C** mekânlarının (kamera 5–8 ve 17–20) klipleriyle eğitildi ve test edildi.
- Kameralar arası kimlik etiketi yalnız E_s01, E_s02 ve E_s03'te vardır.

## 6. Dizin yapısı

```
cafe/
  config.py      ayarlar ve bütün yollar
  core/          ortak kod: her parça kullanır, kendisi hiçbirine bağlı değildir
    tracking/      tek kamera: poz, ReID, Deep OC-SORT, duruş, bölgeler
    multicam/      kalibrasyon, kameralar arası kimlik, canlı takip, masa ve sıra istatistikleri
    activity/      GroupNet, özellikler, grup kararları, sunum videosu
    results/       dashboard'un okuduğu dosyalar, kat planı
    clips.json     dashboard'daki klipler
  analysis/      SERVİS 1: canlı analiz (GPU)
    duzeltmeler.json   elle numara düzeltmeleri
  dashboard/     SERVİS 2: web sunucusu ve arayüz (static/)
    clips/         dashboard kliplerinin kareleri (git dışı, Drive'dan)
  offline/       çevrimdışı işler: prepare, run, activity, build, table_stats, single_camera
  tools/         her araç kendi klasöründe: python -m cafe.tools.<araç>
scenes/          mekân ve kesit geometrisi
data/cafe_rt/    dashboard'da olmayan kesitler ve etiketler
models/          ağırlıklar (git dışı)
outputs/         sonuçlar (git dışı)
docs/            ayrıntılı belgeler
tests/           birim testleri; tests/system: sistem ve stres testleri
```

## 7. Araçlar

Her araç `python -m cafe.tools.<araç> --help` ile seçeneklerini gösterir.

| Araç | Ne yapar |
|---|---|
| `rebuild_sequence` | Bir kesitin karelerini zip'ten çıkarır, yeni kesit ekler |
| `make_clips` | Zip'ten rastgele, senkron mp4 kesitleri |
| `run_clip` | Yeni videoları tek komutla işler (geometri taşıma + takip) |
| `calib_assist` | İnsansız arka plan, nokta adayları, kesitler arası eşleme |
| `calib_lines` | Kaçış noktalarından lens katsayısı ve odak |
| `landmark_tool` | Dört kamerada ortak noktaları işaretleme (tarayıcı) |
| `bundle_calib` | Dört kameranın birlikte kalibrasyonu (`cameras.json`) |
| `validate_calib` | Kalibrasyonun ölçümsüz doğrulaması |
| `calib_check` | Eklem noktalarıyla etiketsiz denetim (medyan < 8 px, p90 < 18 px) |
| `refine_rotation` | Kamera dönmesi inceltmesi (`cameras_rot.json`) |
| `transfer_seq` | Kalibrasyonu ve bölgeleri, kameraları dönmüş kesite taşır |
| `zone_tool` | Masa, kasa, sıra, personel ve ayna bölgeleri (tarayıcı) |
| `table_tool`, `seed_table_corners`, `apply_table_corners` | Masa köşelerini çizme, taşıma, dosyalara yazma |
| `match_tables` | Kameraların masa numaralarını eşler (`tables.json`) |
| `staff_tool` | Personel kaydı (`staff.json`) |
| `replay_ids` | Pencereli kimliğin kayıtlı veriyle yeniden oynatılması |

Yeni bir mekân için sıra: `calib_assist background` → `calib_lines` → `landmark_tool` → `bundle_calib` → `validate_calib` →
`zone_tool` / `table_tool` → `match_tables --geometry` → `staff_tool`; ilk takipten sonra `calib_check`.

## 8. Bilinen sınırlar

- Kalabalıkta ya da biri öbürünün önünden geçerken numara kısa süre yanlış kişiye geçebilir.
- Masa doluluğu için etiket yoktur, doğruluğu ölçülmemiştir.
- Canlı takibin ayarları ölçüldüğü 12 kesitte seçildi; bağımsız test kesiti yoktur.
- Café'de aynı oyuncular bütün mekânlarda yer alır; bu yüzden çok kameralı takip yalnız MSMT17 ile eğitilmiş ReID kullanır.
