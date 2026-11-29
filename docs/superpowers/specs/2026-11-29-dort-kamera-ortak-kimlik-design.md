# Dört kamerada ortak kişi kimliği: tasarım

29 Kasım 2026. Durum: kullanıcı tarafından onaylandı.

> **Durum (29 Kasım 2026):** Görev 1–4 ve lens modeli tamamlandı. Görev 5 (cam13/cam14 kalibrasyonu) kullanıcı kararıyla durduruldu; Görev 6 yapılmadı. Bkz. `docs/homografi_plan.md`, "Dört kamera durumu".

## Amaç

E mekânının dört kamerasında (cam13, cam14, cam15, cam16) aynı kişi, çıktı videosunda her kamerada aynı `G` kimliğiyle
görünmeli. Bugün ortak kimlik yalnız cam15–cam16 çiftinde çalışıyor (`src/run_multicam.py`, `src/global_tracking.py`,
bkz. `docs/homografi_plan.md`).

## Hedefler

- Dört kamera aynı anda işlenir. Her karede her kamerada görünen kişi, eşleşmesi onaylandıysa tek bir `G` alır.
- Aynı `G`, bir karede bir kamerada en fazla bir kişide görünür.
- Ayaktaki ve ayakları görünen kişiler ortak zemin geometrisiyle, oturan kişiler üst gövde epipolar geometrisi ve
  omuz düzlemiyle eşleşir (pilotta işe yarayan yöntem).
- Çıktı: 2×2 ızgara video, kamera başına satırlarla `tracks.csv`, `run.json`.

## Hedef olmayanlar

- F mekânı. Aynı yöntemle sonradan yapılır.
- E_s02 ve E_s03 sekansları. Kameralar sabit olduğu için kalibrasyon sonradan bu sekanslara taşınabilir. Şimdilik
  kalibrasyon dosyaları sekansa bağlı kalır (mevcut doğrulama kuralı).
- Tam 3B kamera kalibrasyonu. *(Lens bozulması düzeltmesi 29 Kasım'da kapsama alındı, bkz. 7. bölüm.)*
- Kameralar arası kimlik için sayısal doğruluk metriği. Veri setinde etiketi yok.

## İstenmeyen sonuç

Yanlış birleşme, bölünmeden daha kötü sayılır. Aynı `G`'nin iki farklı kişide görünmesi videoyu yanıltır. Emin
olunamayan kişi gri kalır.

## Kısıtlar

- Kalibrasyon noktalarını kullanıcı tıklamaz. Noktaları uygulayıcı (ajan) seçer, kullanıcı yalnız kontrol
  görüntülerine bakar. `tools/homography_tool.py` etkileşimli olduğu için noktalar JSON'a doğrudan yazılır ve mevcut
  doğrulama fonksiyonlarıyla (`pair_calibration.calibrate`, `epipolar.calibrate_fundamental`,
  `epipolar.fit_tabletop`, `epipolar.load_seated_matrix`) kontrol edilir.
- cam15–cam16 pilotunun mevcut sonucu korunmalı: ön masadaki üç kişi (G2, G4, G6 olarak bilinen) 3. kare civarında
  ayrı ve doğru ortak kimlik almalı.
- Kameralar geniş açılı, belirgin bozulma var. Homografi hataları görüntü kenarlarında büyür.
- Karşılıklı bakan kameralar (13/14 ↔ 15/16) kişinin önünü ve sırtını görür. OSNet benzerliği bu çiftlerde düşer.

## Yaklaşımlar

| | Yöntem | Kalibrasyon yükü | Neden seçildi / elendi |
|---|---|---|---|
| A | Her kamera çiftine ayrı zemin + epipolar + masa üstü kalibrasyonu, sonuçların birleştirilmesi | 6 çift, yaklaşık 320–540 nokta tıklaması | Elendi: yük fazla, karşılıklı çiftlerde zayıf |
| **B** | **Her kameranın zemini tek referansa bağlanır; oturanlar için epipolar yalnız ortak oturan gören çiftlerde** | 2 yeni zemin + 2–3 epipolar çifti, yaklaşık 110–260 tıklama | **Seçildi (kullanıcı onayı)** |
| C | Tam 3B kalibrasyon ve 3B üst gövde eşleştirmesi | İç/dış parametre, bozulma | Elendi: bilinen geometri (satranç tahtası) yok, bozulma tahmini riskli |

## Tasarım

### 1. Ortak zemin

- Referans kamera cam15. Mevcut `configs/E_s01_cam15_cam16.json` cam16→cam15 dönüşümünü verir.
- Yeni zemin kalibrasyonları: cam13→cam15 ve cam14→cam15. Bir kameranın cam15 ile yeterli ortak zemin işareti yoksa
  zincir kurulur (örnek: cam13→cam14→cam15) ve dönüşümler çarpılır. Zincirdeki hata birikir, bu yüzden doğrudan
  bağlantı tercih edilir.
- İki kamera arasındaki zemin aktarımı referans üzerinden türetilir: `H_i→j = inv(H_j→ref) · H_i→ref`.
- Mesafe kararı mevcut kuraldaki gibi kişi kutusu yüksekliğine oranlanır, ancak referans görüntüde değil çiftin
  numarası küçük kamerasının görüntüsünde ölçülür. Diğer kameranın ayak noktası bu görüntüye taşınır ve bu
  kameradaki kutu yüksekliği kullanılır (bugün cam15–cam16 için yapılanın aynısı). Kişi cam15'te hiç görünmese de
  (yalnız 13 ve 14'te) karar verilebilir. *(Uygulayıcı kararı.)*
- Her kameranın kalibre edilmiş zemin bölgesi (dışbükey zarf) mevcut `overlap` alanıyla aynı mantıkta tutulur.

### 2. Ortak masalar

- Her kameranın yerel masa numaraları tek bir ortak masa numarasına eşlenir. Bir masa birkaç kamerada görünebilir.
- Eşleme, zemin kalibrasyon dosyalarındaki mevcut `tables` alanıyla aynı biçimde tutulur. Ortak numara olarak
  referans kameranın numarası, referansta görünmeyen masalar için yeni numaralar kullanılır.

### 3. Oturan kişiler

- Epipolar ve masa üstü kalibrasyonu yalnız aynı oturan kişileri gerçekten gören çiftlere yapılır. Mevcut:
  cam15–cam16. Muhtemel yeniler: cam13–cam14 ve en az bir çapraz çift. Hangi çiftlerin gerektiğine kare
  görüntülerinde ortak oturanlara bakılarak karar verilir.
- Kalibrasyonu olmayan bir çiftte oturan kişi yalnız zemin (ayak görünüyorsa) ya da ortak masa + yüksek görünüş
  benzerliği yoluyla eşleşebilir. Mevcut kurallar aynen geçerli.
- Eşikler (`global_tracking.SETTINGS`) pilot değerleriyle başlar. Karşılıklı çiftlerde görünüş eşiği gerekiyorsa çift
  başına ayrı tutulur; bu değişiklik kontrol karelerinde gösterilen kanıta dayanmalı.

### 4. Kalibrasyon noktalarının seçimi

- Epipolar uyum noktaları: Önce her kameranın karelerinin medyanı alınır; böylece insanlar silinir ve arka plan
  görüntüsü kalır. SIFT eşleşmesi ve RANSAC ile aday noktalar çıkarılır. Aday noktalar elle seçilmiş kontrol
  çiftleriyle doğrulanır. Eşleşme azsa noktalar elle seçilir.
- Zemin ve masa üstü noktaları: Büyütülmüş görüntü kırpıntılarına bakılarak elle seçilir (zemin temas noktaları, masa
  köşeleri). Her nokta için iki kameranın kırpıntısı yan yana kaydedilir.
- Her kalibrasyon dosyası mevcut doğrulamadan geçmeli. Doğrulamayı geçmek için eşik değiştirilmez.
- Kullanıcı için kontrol görüntüleri üretilir: zemin ızgarasının her kameraya izdüşümü ve nokta çiftlerinin yan yana
  kırpıntıları.

### 5. Dört kamerada kimlik ataması

- Her karede, geometrisi bulunan her kamera çifti için aday puanları hesaplanır. Puan hesabı mevcut
  `pair_score` mantığıyla yapılır; çift başına doğru zemin aktarımı, ortak masa, epipolar ve omuz düzlemi kullanılır.
- Çift içinde belirsiz aday reddedilir (`ambiguity_margin`) ve bire bir atama yapılır (bugünkü gibi).
- Bir aday kenar 3 ardışık karede doğrulanınca onaylanır (`confirmation_frames`).
- Onaylı kenarlar kimlik gruplarını birleştirir (union-find). Birleştirme şu durumlarda reddedilir:
  - Ortaya çıkan grupta aynı kamerada aynı anda aktif iki yerel kimlik olacaksa.
  - İki taraf da zaten farklı birer `G` taşıyorsa. İki ayrı `G` hiçbir zaman birleştirilmez. Bu, bölünmüş bir kimliğin
    (pilottaki G1/G11 gibi) iyileşmemesi pahasına yanlış birleşmeyi önler. *(Uygulayıcı kararı.)*
- Bir yerel kimlik bir kez `G` aldıysa onu korur. Relinker birleşmesi ve zaman aşımı kimlik tablosuna uygulanır
  (bugünkü `remap` gibi).
- Kenarlar dolaylı da çalışır: cam13–cam15 kenarı yoksa ama cam13–cam14 ve cam14–cam15 onaylıysa, kişi üç kamerada
  aynı `G`'yi alır.

### 6. Komut, yapılandırma ve çıktı

- Komut: `python src/run_multicam.py --seq E_s01 --cams 13 14 15 16 --rig configs/E_s01_rig.json`.
- `configs/E_s01_rig.json`: referans kamera, kamera başına zemin kalibrasyon dosyası (`cam→ref` ya da zincir), varsa
  çift başına epipolar dosyası, ortak masa eşlemesi. Çift dosyaları mevcut biçimde kalır.
- İki kameralı mevcut komut (`--cams 15 16 --calibration ...`) çalışmaya devam eder. İçeride tek çiftli bir rig
  olarak aynı koddan geçer. *(Uygulayıcı kararı.)*
- Çalıştırma ve testler için boxmot 26.0.0 ve CUDA kurulu mevcut ortam:
  `C:\Users\emrez\AppData\Local\Temp\cafe-multicam-1795896640577\Scripts\python.exe`. Sistem Python'unda boxmot yok.
  Bu ortam geçici klasörde olduğu için silinebilir; silinirse README'deki kurulum adımlarıyla yeniden kurulur.
- `outputs/multicam/E_s01_cam13_cam14_cam15_cam16/`:
  - `grid.mp4`: 2×2 ızgara (üstte 13, 14; altta 15, 16), kutularda `G` ve küçük yerel kimlik, onaysızlar gri.
  - `tracks.csv`: `frame, camera, local_id, global_id, local_table, shared_table, status, x1, y1, x2, y2`.
  - `run.json`: kullanılan kalibrasyonlar, ayarlar, kare sayısı, ortak kimlik sayısı, durum.

### 7. Lens bozulması (kapsama sonradan eklendi)

cam13 ve cam14 ile cam15 arasındaki ortak alan görüntü kenarlarına düşüyor. Geniş açılı lensin bozulması orada
homografi ve epipolar modeli bozuyor (bkz. ledger). Her kamera için tek parametreli bölme modeli tahmin edilir. Bütün
rig kalibrasyonu ve eşleştirme düzeltilmiş koordinatlarda yapılır. Çizim ve CSV kaynak piksellerinde kalır.

## Doğrulama

1. Tüm kalibrasyon dosyaları mevcut doğrulama fonksiyonlarından eşik değişmeden geçer. Bunu her dosyayı yükleyen bir
   test sağlar.
2. Kontrol görüntülerinde zemin ızgarası dört kamerada zemin çizgileriyle örtüşür.
3. `GlobalTracker` testleri dört kamera için genişletilir:
   - Dolaylı bağlantı.
   - Aynı kamerada iki kişiyi tek gruba sokacak birleşmenin reddi.
   - Kimlik devri ve zaman aşımı.
   - Mevcut iki kameralı testler aynen geçer.
4. E_s01 315 karede dört kamerayla çalışır ve `run.json` `complete` döner. Bütün CSV'de aynı karede aynı kamerada
   yinelenen `G` yoktur.
5. Elle kontrol: 100., 180. ve 250. karelerde en az iki kamerada görünen her kişi için kırpıntılar karşılaştırılır.
   Doğru ortak kimlik, yanlış birleşme ve kaçırılan eşleşme sayıları tablo halinde raporlanır. Kabul ölçütü: yanlış
   birleşme 0. Ön masadaki üç kişi cam15 ve cam16'da ayrı ve doğru `G` alır. Bu üç kişi başka bir kamerada görünüyorsa
   orada da aynı `G` alır.
6. cam15–cam16 iki kameralı komutu yeniden çalıştırılır. Ön masa sonucu korunur.

## Uygulayıcıya bırakılanlar

- Kalibrasyon için hangi karelerin ve hangi işaretlerin kullanılacağı.
- Hangi çapraz çiftin oturanlar için kalibre edileceği. Karar, ortak oturan kişilere bakılarak verilir.
- Union-find birleştirmesinin veri yapısı ve kod düzeni. Mevcut `GlobalTracker` genişletilebilir ya da yerine yeni
  bir sınıf yazılabilir.
- Izgara videonun yerleşimi ve etiket boyutları.
