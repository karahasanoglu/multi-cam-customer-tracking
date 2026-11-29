# Kameralar arası ortak kimlik: dosya dosya 5N1K

Bu belge, dört kamerada (cam13–16) aynı kişiye aynı global ID'yi (`G`) veren akışı dosya dosya anlatıyor. Her dosya
için altı soru cevaplanıyor:

- **Ne:** Dosya ne yapar?
- **Neden:** Neden gerekli?
- **Nasıl:** Hangi yöntemle, hangi eşiklerle çalışır?
- **Ne zaman:** Akışın hangi adımında çalışır?
- **Kim:** Onu kim çağırır, o kimi çağırır?
- **Nerede:** Girdisi ve çıktısı nerede?

## Akışın özeti

```
Her kamera (cam13..16), senkron kareler
  └─ run_pose_tracking_lstm.make_step     tespit + takip + ReID vektörü  → yerel ID (local_id)
       ├─ common.Tracker (Deep OC-SORT + reid.Relinker)
       └─ common.Scene                    masa ataması (TableState)
run_global_ids.collect                    4 kamerayı kare kare okur, iz kayıtlarını toplar
  └─ global_tracking.MultiCamTracker      yalnız cam15–16: zemin + epipolar → zorunlu bağlar
tools/compare_reid.py                     izler için BoxMOT osnet_ibn vektörleri + galeri (npz)
run_global_ids.build_tracklets            iz başına özet: kareler, vektör, masa, kutu, kroki konumu
global_ids.cluster_tracklets              görünüş kümeleme + kısıtlar → global ID (G)
run_global_ids (2. geçiş)                 grid.mp4, tracks.csv, clusters.csv
tools/eval_global_ids.py                  etiketli kişilerle ölçüm
```

Terimler:
- **Yerel ID:** Bir kameranın takipçisinin kişiye verdiği numara (`cam15:4`).
- **İz (tracklet):** Bir yerel ID'nin video boyunca topladığı bütün kareler.
- **Global ID (G):** Kameralar arası ortak kimlik.

---

## 1. Tek kamera katmanı (yerel ID üretimi)

### `src/run_pose_tracking_lstm.py` → `make_step`
- **Ne:** Bir kamerada bir kareyi işleyen fonksiyonu kurar: tespit, ReID, takip, duruş.
- **Neden:** Kameralar arası eşleşmenin girdisi kamera başına kararlı yerel ID'lerdir.
- **Nasıl:** YOLO pose ile kutu ve 17 keypoint bulunur. OSNet ile vektör çıkarılır (`reid.ReID`). Ardından
  `common.Tracker` ve LSTM duruş sınıflandırması (`lstm_posture.TrackPosture`) çalışır. `with_embeddings=True`
  verilirse her iz için ReID vektörünü de döndürür. `models=` ile YOLO ve OSNet dört kamerada paylaşılır.
- **Ne zaman:** Her karede, her kamera için.
- **Kim:** `run_global_ids.collect` ve `run_multicam.run` çağırır.
- **Nerede:** Girdi kare (BGR). Çıktı: `(boxes, ids, scores, kpts, decisions, merges, expired)` ve vektörler.

### `src/common.py` → `Tracker`, `Scene`
- **Ne:** `Tracker`: Deep OC-SORT + Relinker. `Scene`: masa, personel ve doluluk kararları.
- **Neden:** Yerel ID'lerin kopmaması ve kişinin hangi masada oturduğu, masa kısıtı için gerekli.
- **Nasıl:** `Tracker`, BoxMOT `_track_detections` ile eşleştirir; çıkan ID'leri Relinker'dan geçirir. `Scene.tables`
  her iz için `zones.TableState` tutar; kişinin o karedeki yerel masa numarası buradan okunur.
- **Ne zaman:** `make_step` içinde, her karede.
- **Kim:** `make_step` ve `run_global_ids.collect` (`scenes[c].update`).
- **Nerede:** Yapılandırma `configs/deepocsort.yaml`, bölgeler `data/cafe_rt/sequences/<seq>/camXX/zones.json`.

### `src/reid.py` → `ReID`, `Relinker`
- **Ne:** `ReID`: kişi kırpıntısından 512 boyutlu, birim uzunlukta vektör. `Relinker`: kaybolup kısa süre sonra geri
  gelen kişiye eski yerel ID'yi geri verir.
- **Neden:** Kişi masanın ya da başka birinin arkasında kaybolduğunda yeni ID almasın; kameralar arası eşleşme daha az
  parçayla uğraşsın.
- **Nasıl:** Yeni iz, ilk 3 karesinde son 2 saniyede kaybolmuş izlerle karşılaştırılır. Şartlar:
  - Galeri benzerliği ≥ 0,75.
  - Mesafe ≤ `(0,5 + 4 × geçen sn) × kutu boyu`.

  Eşleşme Macar algoritmasıyla yapılır. Birleşmeler `merges` (eski → yeni) olarak bildirilir.
- **Ne zaman:** `Tracker.__call__` içinde, her karede.
- **Kim:** `common.Tracker`.
- **Nerede:** Ağırlık `models/osnet_x1_0_cafe.pt` (`config.REID_MODEL`). Eşikler `configs/deepocsort.yaml` içinde,
  `relink` bölümü.

---

## 2. Kamera çifti geometrisi (cam15–cam16)

### `src/pair_calibration.py`
- **Ne:** İki kamera arasında zemin homografisini hesaplar ve doğrular.
- **Neden:** Aynı noktaya basan ayaklar iki görüntüde homografiyle örtüşür. Yan yana kameralarda en güvenilir kanıt
  budur.
- **Nasıl:** `calibrate()`: en az 6 uyum ve 2 kontrol çifti ister. `cv2.findHomography` (ikinci → birinci kamera)
  hesaplanır. Uyum ve kontrol hatası köşegenin %1'ini (1920×1080'de 22 px) aşarsa reddedilir. `project()` bir noktayı
  matrisle taşır.
- **Ne zaman:** Kalibrasyon yüklenirken bir kez; `project` her karede.
- **Kim:** `rig.rig_from_pair`, `tools/homography_tool.py`, `global_tracking`.
- **Nerede:** `configs/E_s01_cam15_cam16.json` (fit, check, tables).

### `src/epipolar.py`
- **Ne:** Oturan kişiler için iki geometri: epipolar matris (F) ve omuz düzlemi dönüşümü.
- **Neden:** Oturan kişinin ayakları masanın arkasında kalır, zemin homografisi kullanılamaz.
- **Nasıl:**
  - `calibrate_fundamental`: en az 8 uyum + 2 kontrol çifti, MAGSAC ile F. Kontrol hatası ≤ 12 px.
  - `fit_tabletop`: masa üstü homografisi (≥ 4 çift, hata yalnız kullanılan yönde ≤ 12 px).
  - `load_seated_matrix`: zemin ve masa düzlemini aynı ölçeğe getirir (özdeğer yöntemi). Omuz düzlemini
    `zemin + 1,8 × (masa − zemin)` ile yaklaşık kurar.
- **Ne zaman:** Yüklemede bir kez.
- **Kim:** `rig.rig_from_pair`, `tools/homography_tool.py`.
- **Nerede:** `configs/E_s01_cam15_cam16_epipolar.json` (fit, check, tabletop).

### `src/rig.py` → `rig_from_pair`, `PairGeometry`
- **Ne:** Kalibre çiftin bütün geometrisini tek nesnede toplar: zemin matrisi, F, omuz matrisi, zemin zarfları, masa
  eşlemesi.
- **Neden:** Eşleştirici geometrinin nereden geldiğini bilmeden tek bir arayüzle çalışsın.
- **Nasıl:** Zemin dosyasını yükler. Yanındaki `<ad>_epipolar.json` dosyasını varsa kendisi bulur.
  `PairGeometry(ground, fundamental, seated_matrix)` üretir.
- **Ne zaman:** Çalışma başında bir kez.
- **Kim:** `run_multicam.run`, `run_global_ids.collect`.
- **Nerede:** `configs/E_s01_cam15_cam16*.json`.

### `src/global_tracking.py` → `observe`, `pair_score`, `MultiCamTracker`
- **Ne:** Kare kare, kamera çifti için ortak kimlik verir.
- **Neden:** cam15–16'da geometri güçlü kanıt. Burada kurulan eşleşmeler dört kameralı kümelemede zorunlu bağ olur.
- **Nasıl:**
  - `observe`: Kişinin zemin noktasını çıkarır. Bileklerin güveni ≥ 0,5 olmalı ve bilekler kutunun alt %18'inde
    durmalı. Oturan kişide ayrıca dizler görünmeli. Nokta kalibre zemin zarfının içinde mi, ona da bakar.
  - `pair_score`:
    - **Ayaktaki kişi:** görünüş ≥ 0,75 ve ayak mesafesi ≤ kutu boyunun yarısı. Puan, ikisinin ortalaması.
    - **Ayak yok:** aynı ortak masa + görünüş ≥ 0,85.
    - **Oturan kişi, F varsa (`seated_pair_score`):** aynı masa, görünüş ≥ 0,43, epipolar hata ve omuz düzlemi hatası
      eşik altında.
  - `MultiCamTracker.update`: Çift başına puan matrisi kurulur. `resolve` belirsiz adayı (fark < 0,05) eler, Macar
    algoritmasıyla bire bir eşleştirir. Eşleşme 3 ardışık karede tekrar ederse G verilir. İki farklı G 6 karede
    doğrulanır ve hiçbir kamerada çakışma yoksa birleşir. Aynı G aynı karede bir kamerada iki kişiye verilmez.
- **Ne zaman:** Her karede (`run_multicam`) ya da birinci geçişte (`run_global_ids.collect`).
- **Kim:** `run_multicam.run`, `run_global_ids.collect`.
- **Nerede:** Eşikler aynı dosyada, `SETTINGS` sözlüğünde.

### `src/run_multicam.py`
- **Ne:** İki kameralı pilotun giriş betiği. Yan yana video ve CSV üretir. Video yardımcılarını (`align_frames`,
  `compose_panes`, `draw_id`) da içerir.
- **Neden:** cam15–16 geometrisini tek başına göstermek ve sınamak için.
- **Nasıl:** İki kamerayı senkron okur, her karede `MultiCamTracker` çalıştırır.
- **Ne zaman:** Elle çalıştırılır:
  ```powershell
  python src/run_multicam.py --seq E_s01 --cams 15 16 --calibration configs/E_s01_cam15_cam16.json
  ```
- **Kim:** Kullanıcı. Yardımcı fonksiyonlarını `run_global_ids.py` kullanır.
- **Nerede:** Çıktı `outputs/multicam/E_s01_cam15_cam16/` (`paired.mp4`, `tracks.csv`, `run.json`).

---

## 3. Dört kameralı ortak kimlik

### `src/run_global_ids.py`
- **Ne:** Dört kameralı ortak kimliğin giriş betiği.
- **Neden:** cam13/14 için hassas geometri kurulamadı (karşı açı, lens bozulması, ortak zemin noktası yok). Bu yüzden
  ortak kimlik görünüşe ve kısıtlara dayanıyor; geometri yalnız olan yerde ek kanıt.
- **Nasıl:**
  1. **`collect`:** Dört kamerayı `align_frames` ile senkron okur, her kamerada `make_step` çalıştırır. Her iz için
     kareleri, kutu boylarını, yerel masa numarasını ve OSNet vektörlerini kaydeder. Vektörler "iyi kırpıntı" olarak
     ikiye ayrılır (`good_crops`: kutu ≥ 80 px, kenara değmiyor, başka kutuyla IoU < 0,3). cam15–16 için
     `MultiCamTracker` çalıştırır; aynı G'yi alan yerel ID'ler zorunlu bağ olur. Sonuç önbelleğe yazılır
     (`outputs/global_ids/<seq>_..._cache.pkl`, `--reuse` ile tekrar kullanılır).
  2. **`build_tracklets`:** Relinker takma adlarını çözer (`resolve`). Kısa izleri (< 0,6 sn) ve ortanca kutu boyu
     150 px'in altındakileri dışarıda bırakır. Yerel masaları `configs/E_s01_tables.json` ile ortak masaya çevirir.
  3. **Vektör ve galeri:** `--features` verilirse vektörler ve galeriler `tools/compare_reid.py` npz dosyasından
     alınır.
  4. **Kutular ve konum:** Her izin kare → kutu sözlüğü doldurulur (hız kuralı için). Kroki varsa, masada olmayan
     karelerde ayak noktası `floor_plan` ile metreye çevrilir.
  5. **`cluster_tracklets`:** Varsayılanlar: `min_sim=0.60`, `--similarity gallery`, `--max-dist 1.5`.
  6. **2. geçiş:** Kareleri yeniden okur; `frame_ids` ile her kutunun G'sini bulur. Relinker'ın sonradan birleştirdiği
     iki ID aynı karede görünüyorsa G yalnız asıl ID'ye verilir. Çizim `draw_id` ve `compose_panes` ile yapılır.
- **Ne zaman:** Elle:
  ```powershell
  python src/run_global_ids.py --seq E_s01 --cams 13 14 15 16
  python tools/compare_reid.py --models osnet_ibn_x1_0_msmt17.pt
  python src/run_global_ids.py --reuse --features outputs/global_ids/features_osnet_ibn_x1_0_msmt17.npz
  ```
- **Kim:** Kullanıcı.
- **Nerede:** Çıktı `outputs/global_ids/E_s01/`: `grid.mp4`, `tracks.csv` (`frame, camera, local_id, global_id,
  x1..y2`), `clusters.csv`, `run.json`.

### `src/global_ids.py` → `Tracklet`, `cluster_tracklets`
- **Ne:** İzleri görünüşe göre kümeleyip her kümeye bir global ID verir.
- **Neden:** Çevrimdışı karar, bütün videoya bakarak daha tutarlı kimlik üretir. Kısıtlar fiziksel olarak imkânsız
  birleşmeleri engeller.
- **Nasıl:** regob/vehicle_mtmc (MIT) `mtmc_clustering` uyarlaması.
  1. Zorunlu bağlar başlangıç kümelerini kurar; Kısıt A'yı bozan bağ atlanır.
  2. İz çifti benzerliği:
     - `mean`: ortalama vektörlerin kosinüsü.
     - `gallery`: en net 10 kırpıntının galerileri arasındaki en iyi 3 benzerliğin ortalaması.
  3. Küme benzerliği, çapraz iz çiftlerinin ortalamasıdır (average linkage). En benzer çift bir max-heap'ten alınır,
     eskimiş girişler `version` sayacıyla atlanır.
  4. Benzerlik `min_sim` altına düşünce durulur. Kümeler ilk göründükleri kareye göre numaralanır.

  Birleşme öncesi `_compatible` kısıtları (biri "hayır" derse birleşme olmaz):

  | Kısıt | Kural | Fonksiyon |
  |---|---|---|
  | A | Aynı kamerada zamanda örtüşen iki iz aynı kişi olamaz | `_compatible` |
  | B | Farklı kameralardaki kümeler en az `min_overlap=3` kare birlikte görülmüş olmalı | `_compatible` |
  | Masa | Birlikte görüldükleri en az 5 karede farklı ortak masadaysalar (ve bu, aynı masada oldukları kareden fazlaysa) birleşmez | `_table_conflict` |
  | Hız | Aynı kameranın iki parçası arasında ayak ≤ `(0,5 + 4 × boşluk sn) × kutu boyu` kaymalı | `_reachable` |
  | Kroki | En az 5 ortak karede krokideki ortanca uzaklık ≤ 1,5 m olmalı | `_too_far` |
- **Ne zaman:** `run_global_ids` içinde, birinci geçişten sonra bir kez.
- **Kim:** `run_global_ids.main`.
- **Nerede:** Girdi `Tracklet` listesi ve zorunlu bağlar. Çıktı `{(kamera, yerel_id): G}`.

### `src/lens.py`
- **Ne:** Tek parametreli lens bozulma modeli: `undistort_points`, `distort_points`, `undistort_image`.
- **Neden:** Geniş açılı kameralarda görüntü kenarları bükülür; homografi ve kroki düz çizgi varsayar.
- **Nasıl:** Bölme modeli: `p_u = c + (p − c)(1 + k) / (1 + k r²)`. `r`, yarı köşegene göre normalize uzaklık.
  Merkez ve köşeler yerinde kalır. Dört kamera için ortak `k = −0,26`, kenar düzlüğü taramasıyla bulundu
  (`calib_assist.py lens`).
- **Ne zaman:** Kroki yüklenirken ve noktalar krokiye çevrilirken.
- **Kim:** `floor_plan`, `tools/build_plan.py`, `tools/calib_assist.py`.
- **Nerede:** `configs/lens.json` (bilgi amaçlı); kullanılan değer plan dosyasının içinde.

### `src/floor_plan.py` → `load_plan`, `PlanCamera.to_plan`
- **Ne:** Her kamerayı yaklaşık kat planına (metre) bağlayan homografiler.
- **Neden:** Kaba konum kuralı ("1,5 m'den uzaktaki iki iz aynı kişi değildir") için ortak koordinat sistemi gerekir.
- **Nasıl:** Plan dosyasındaki `[[u, v], [X, Y]]` çiftlerinden `cv2.findHomography` hesaplanır. Uyum ve kontrol hatası
  > 0,75 m ise kalibrasyon reddedilir. Referans kamera (cam15) 4 tam köşeyle tanımlanır ve kontrol noktası istemez.
  `to_plan`: ham piksel → lens düzeltmesi → homografi.
- **Ne zaman:** `run_global_ids` içinde yüklemede bir kez, sonra iz başına.
- **Kim:** `run_global_ids.main`, `tools/build_plan.py`, `tools/calib_assist.py plan`.
- **Nerede:** `configs/E_s01_plan.json`.

---

## 4. Araçlar

### `tools/compare_reid.py`
- **Ne:** BoxMOT ReID modellerini etiketli kişilerde karşılaştırır ve iz vektörlerini kaydeder.
- **Neden:** Projenin Café ince ayarlı OSNet'i kameralar arası eşleşmede zayıf kaldı (AUC 0,821). Daha iyi modeli
  ölçerek seçmek gerekiyordu.
- **Nasıl:**
  - Önbellekteki kutulardan her 3 karede bir iyi kırpıntıların vektörünü çıkarır; iyi kırpıntısı olmayan izler için
    bütün kırpıntılara düşer.
  - İz başına ortalama vektör ve en net 10 kırpıntıdan galeri tutar. Netlik puanı = kutu boyu × Laplacian varyansı.
  - Etiketli kişilerde AUC hesaplar: ortalama ve galeri yöntemiyle ayrı, karşılıklı kameralar için ayrıca.

  Sonuçlar:

  | Model | AUC |
  |---|---:|
  | Café OSNet | 0,821 |
  | `osnet_ibn_x1_0_msmt17` | 0,928 |
  | `osnet_ibn_x1_0_msmt17` + galeri | **0,962** |
- **Ne zaman:** Birinci geçişten sonra, kümelemeden önce.
- **Kim:** Kullanıcı. Çıktısını `run_global_ids --features` okur.
- **Nerede:** `outputs/global_ids/features_<model>.npz` (`keys`, `feats`, `gallery`, `gallery_n`).

### `tools/build_plan.py`
- **Ne:** Yaklaşık krokiyi (`configs/E_s01_plan.json`) üretir.
- **Neden:** cam13/14 için elle nokta seçimi başarısız oldu. Kroki, doğrulanmış kişilerin ayak noktalarından otomatik
  kuruldu.
- **Nasıl:**
  - **Ölçek:** cam15'te orta masa köşeleri 1,4 × 0,8 m dikdörtgen kabul edilir.
  - **Diğer kameralar:** Güvenilir kümelerdeki kişilerin aynı karedeki ayak noktaları (lens düzeltilmiş) RANSAC (25 px)
    ile cam15'e, oradan krokiye bağlanır. Inlier'lardan ızgaraya yayılmış uyum ve kontrol noktaları seçilir.
  - **Doğrulama:** Aynı yöntem cam16 için pilotun elle seçilmiş zemin noktalarında 9–54 px hata verdi.
- **Ne zaman:** Bir kez, kümeleme sonrasında.
- **Kim:** Kullanıcı (`--table ... --trusted ...`).
- **Nerede:** Girdi önbellek ve `clusters.csv`; çıktı `configs/E_s01_plan.json`.

### `tools/eval_global_ids.py`
- **Ne:** Ortak kimlik çıktısını elle doğrulanmış kişilere göre ölçer.
- **Neden:** Veri setinde kameralar arası kimlik etiketi yok.
- **Nasıl:** Her etiket kutusu aynı kare ve kameradaki çıktı kutusuna IoU ≥ 0,5 ile eşlenir. Üç sayı raporlanır:
  - Yanlış birleşme: iki etiketli kişide aynı G.
  - Doğru kamera çifti bağı.
  - Bölünme: aynı kişide farklı G.
- **Ne zaman:** Her `run_global_ids` çalıştırmasından sonra.
- **Kim:** Kullanıcı.
- **Nerede:** `tests/data/e_s01_identities.json` (7 kişi, f160).

### `tools/homography_tool.py` ve `tools/calib_assist.py`
- **Ne:**
  - `homography_tool.py`: Kamera çifti için etkileşimli zemin/epipolar nokta seçme aracı.
  - `calib_assist.py`: Kalibrasyon yardımcıları: medyan arka plan, SIFT adayları, nokta kırpıntıları, lens tahmini,
    kroki mozaiği.
- **Neden:** Kalibrasyon dosyalarını üretmek ve kontrol etmek.
- **Ne zaman:** Kalibrasyon sırasında, bir kez.
- **Nerede:** Çıktı `configs/` ve `outputs/calibration/`.

---

## 5. Yapılandırma dosyaları

| Dosya | Ne | Kim okur |
|---|---|---|
| `configs/E_s01_cam15_cam16.json` | cam15–16 zemin noktaları, masa eşlemesi | `rig.rig_from_pair` |
| `configs/E_s01_cam15_cam16_epipolar.json` | cam15–16 epipolar ve masa üstü noktaları | `rig.rig_from_pair` |
| `configs/E_s01_tables.json` | Kamera başına yerel masa → ortak masa | `run_global_ids` |
| `configs/E_s01_plan.json` | Kamera → kroki homografi noktaları | `floor_plan.load_plan` |
| `configs/lens.json` | Lens katsayısı (bilgi amaçlı) | — |
| `tests/data/e_s01_identities.json` | Ölçüm etiketleri | `eval_global_ids`, `compare_reid` |

---

## 6. Testler

| Test dosyası | Neyi sınar |
|---|---|
| `tests/test_global_ids.py` | Kısıt A/B, masa, hız, kroki kuralı, zorunlu bağ, galeri benzerliği, takma ad çakışması |
| `tests/test_multicam.py` | Çift eşleştirme (zemin, oturan, belirsizlik), dört kamerada dolaylı bağ, G birleşmesi, yinelenen G olmaması |
| `tests/test_epipolar_calibration.py` | F ve masa üstü doğrulaması, pilot kalibrasyon dosyalarının yüklenmesi |
| `tests/test_floor_plan.py` | Kroki homografisi, hata reddi, lens sırası |
| `tests/test_lens.py` | Lens modeli |
| `tests/test_rig.py` | Pilot çift geometrisi |

```powershell
python -m unittest discover -s tests
```

---

## 7. Sonuç (E_s01, IBN + galeri, `min_sim=0.60`)

- **İz ve küme:** 54 iz, 20 küme.
- **Etiketli kişilerde:** yanlış birleşme 0, doğru kamera çifti bağı 14, bölünme 1.
  - Bölünme: kırmızı tişörtlü kadının cam14 izi. G4'teki izlerle ortalama galeri benzerliği 0,577, eşik 0,60.
- **Yinelenen G:** 0 (aynı kare ve kamerada iki kişide aynı G yok).
- **Seçilen ödünleşim:** Yanlış birleşme bölünmeden daha kötü sayıldı. `min_sim=0.55` bölünmeyi gideriyor ama cam13'te
  yanlış bir birleşmeyi geri getiriyor.
