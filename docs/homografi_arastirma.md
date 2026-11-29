# Dört kamerada zemin homografisi: saha erişimi olmadan seçenekler, sıralama ve uygulama planı

Tarih: 29 Kasım 2026. Kapsam: Café veri seti, mekân E (cam13–cam16), yerelde E_s01, E_s02, E_s03 sekansları.
Rapor dili Türkçe. Bu rapordaki sayılar üç türdendir ve metinde ayrı işaretlenmiştir: **[kaynak]** yayından alınan sayı,
**[ölçüm]** bu araştırma sırasında proje görüntüleri üzerinde salt-okunur betiklerle ölçtüğüm sayı, **[tahmin]** kendi yargım.
Proje dosyalarına dokunulmadı; betikler yalnızca scratchpad klasöründedir (Ek A).

## 0. Yönetici özeti

1. **Café yazarlarından kalibrasyon gelmeyecek.** Makalede, proje sayfasında ve repoda kamera parametresi, kat planı ya da yerleşim
   şeması yok. Repo sahibi, GitHub issue #8'de (30 Nisan 2025) dört kameranın iç ve dış parametrelerinin kendilerinde olmadığını yazdı.
2. **"Her kamerayı ortak metrik plana ayrı ayrı bağla" fikri doğru, ama koşullu.** H_13→15 = H_15→plan⁻¹ · H_13→plan eşitliği
   cebirsel olarak geçerli. Ortak plan ise kameraların ortak bir *3B yapıyı* görmesinden gelir. Bu yapı zemin noktası olmak zorunda
   değil: masa köşeleri, fan, buzdolabı, paravan kenarları, duvar-zemin çizgileri, dikey kenarlar yeterli. Ayrıca ikili homografiler
   H_ij = H_j⁻¹ H_i mutlak ölçekten bağımsızdır; ölçek yalnızca metre cinsinden eşikleri ve hızları etkiler.
3. **Önerilen yol (A1):** ortak lens/odak tahmini → Manhattan kaçış noktalarından kamera dönmeleri → 40–60 statik landmark ve
   zemin/duvar çizgisi → "dönme bilinen" doğrusal öteleme çözümü → paylaşılan iç parametreli demet ayarı (BA) → zemin düzlemi ve
   H_i(z) → ölçüm gerektirmeyen doğrulama. Tahmini süre 6–7 gün **[tahmin]**. İlk 2–3 günde çıkan masa düzlemi zinciri (A2) hem
   ara ürün hem yedek.
4. **Bu araştırmada ölçtüğüm ve plana doğrudan etki eden bulgular:**
   - Kameralar bir sekans içinde sabit (kare–arka plan kayması 0,18–0,28 px) **[ölçüm]**, ama **sekanslar arasında yeniden
     yönlendirilmiş**: cam13 ≈1 px, cam15 ≈10 px, cam16 62–92 px, cam14 103–110 px kayma **[ölçüm]**. Kalıntı 0,4–1,4 px olduğu için
     bu kayma saf dönme gibi davranıyor (kamera merkezi aynı). Sonuç: kalibrasyon sekans başına yapılmalı; E_s01 kalibrasyonu
     E_s02/E_s03'e arka plan homografisiyle aktarılıp bağımsız test seti olarak kullanılabilir.
   - Lens modeli (k = −0,26) belirsiz. Tek bir ipucu (4 kameranın kaçış noktalarının dikliği) k ≈ −0,38…−0,42'yi işaret ediyor;
     çizgi-düzlüğü ve dönme-homografisi taramaları k'yı ayırt edemiyor (düz tabanlı eğriler) **[ölçüm]**. k ile odak f birbirine sıkı
     bağlı (k −0,26'dan −0,42'ye giderken f ≈ 770'ten ≈ 545 px'e iniyor) **[ölçüm]**. k yanlışsa hiçbir homografi tabanlı yöntem
     bunu kapatamaz: −0,26 ile −0,40 arasındaki fark, en iyi homografi hizalamasından sonra bile medyan ≈15 px, köşelerde 87 px
     kalıntı bırakır **[ölçüm]**. Bu, cam13/14 için görülen 10–206 px tutarsızlığın bir kısmını açıklayabilir (varsayım, doğrulanmadı).
   - Orta masa dört kamerada da görüntünün orta bölgesinde (kenarda değil) ve üzerindeki telefon/şeker kâğıtları sekans boyunca sabit
     **[ölçüm: arka plan görüntüleri]**. Yani ortak yapı eksik değil; eksik olan, zemin temas noktalarının paylaşımı.
5. **Ölçek** yalnızca önceller (masa yüksekliği 73–76 cm, oturma yüksekliği 45–48 cm, Kore yetişkin boyu) ile kurulur. Birleşik
   belirsizlik 1σ ≈ %4–6, en kötü durumda ±%15 **[tahmin]**. Takip için yeterli: eşik 1,5 m ise %10 hata 1,35–1,65 m demek.
6. **Yedek:** cam15–16 çifti dışında başarısız olursa (a) çift başına epipolar F (≥ 20 landmark, pilotta 24; mevcut araç), (b) masa düzlemi
   ilişkilendirmesi, (c) 3B temel modellerle baş noktası kaldırma (düşük ağırlık), (d) ReID'i ana kanıt, geometriyi yalnız geçen
   çiftlerde kullan.

## 1. Problem ve kesin kısıtlar

Spesifikasyon dört kamerada homografi ister; bugün yalnız cam15↔cam16 elle kurulmuş zemin homografisi (7 uyum + 2 kontrol, kontrol
hataları 7,8 ve 20,4 px, sınır 22 px) ve epipolar F (24+6 nokta, en çok 4,7 px) var. cam13/cam14 için SIFT, iskelet noktası
eşleşmeleri ve elle seçilmiş sabit noktalar iç tutarlılık testlerini geçmedi (birini dışarıda bırakma 10–206 px, paralel düzlem
35–530 px). Yaklaşık kroki (configs/E_s01_plan.json) kişi ayaklarından RANSAC ile kuruldu; cam16'da elle noktalara göre 9–54 px
hata veriyor, yalnızca 1,5 m'lik kaba eleme kuralı olarak kullanılıyor.

Kesin kısıtlar (kullanıcı onayı): kafeye erişim, şerit metre, zemin işareti, ArUco vb. **hiçbir koşulda yok**. Metrik ölçek yalnızca
standart nesne boyutlarından ve insan boyundan gelebilir. Doğrulama ölçülmüş gerçek değerlere dayanamaz. Bu araştırmada model ya da veri
de indirilmedi. Saha erişimli prosedürler (zemin işaretleri, lazer metre) bu nedenle kapsam dışıdır; tek cümleyle: bunlar en kolay
yol olurdu ama seçenek değil.

Başarı ölçütü: (i) her kamera için H_i→plan (zemin) ve H_i(z) (z yüksekliğindeki düzlem), (ii) çift başına H_ij ve F_ij, (iii) her biri
için bir belirsizlik haritası, (iv) Bölüm 8'deki kabul eşiklerini ölçümsüz doğrulamayla geçmek.

## 2. Café veri seti kalibrasyon, kat planı veya yerleşim yayımlıyor mu?

| Konu | Durum | Kaynak |
|---|---|---|
| Kamera iç/dış parametreleri | **Yok.** Repo sahibi dk-kim, issue #8'e (açan: rigved-sanku, 5 Mart 2025) 30 Nisan 2025'te iç ve dış parametrelerin mevcut olmadığını yanıtladı. Issue hâlâ açık. | [issue #8](https://github.com/dk-kim/CAFE_codebase/issues/8) |
| Kat planı, kamera yerleşim şeması, montaj yüksekliği | Makalenin metninde ve ekinde, proje sayfasında, README'de geçmiyor. | [arXiv HTML v2](https://arxiv.org/html/2312.02878v2), [proje sayfası](https://dk-kim.github.io/CAFE), [repo](https://github.com/dk-kim/CAFE_codebase) |
| Kamera modeli | Belirtilmemiş: "RGB cameras", 1920×1080, ortalama 29,9 FPS. Görüntülerdeki geniş açı ve fıçı bozulması aksiyon kamerası tipi lens izlenimi veriyor (doğrulanamadı). | [arXiv HTML v2](https://arxiv.org/html/2312.02878v2) |
| Senkronizasyon | Makalede belirtilmemiş. Yerel README kareleri görsel olarak senkron buluyor; ben de sekans içi kararlılığı doğruladım. | `data/cafe_rt/README.md` |
| Çekim düzeni | 6 mekân × 4 kamera, "aynı sahne dört farklı noktadan"; katılımcılar yönlendirilmiş, çekim Deeping Source desteğiyle. Yani sahne büyük olasılıkla stüdyo benzeri bir set (paravanlar, ışık sehpaları görüntülerde var); halka açık bir kat planı beklenmemeli. | [arXiv HTML v2](https://arxiv.org/html/2312.02878v2) |
| Veri lisansı | Veri için açık lisans metni bulunamadı. Proje sayfasındaki CC BY-SA 4.0 ifadesi web sitesi için. İndirme: ~150 GB Google Drive. | [proje sayfası](https://dk-kim.github.io/CAFE), [POSTECH CVLab](https://cvlab.postech.ac.kr/research/CAFE) |
| İletişim yolu | Sayfalarda e-posta yok. Tek canlı kanal GitHub issue'ları; sahibi yanıt veriyor. Kalibrasyon için kazanç beklenmiyor. Düşük maliyetli tek soru değerli olabilir: hangi kamera ve çözünürlük/FOV modu kullanıldı? Cevap gelirse yayımlanmış lens profili (ör. [Gyroflow profil veritabanı](https://docs.gyroflow.xyz/app/advanced-usage/lens-profiles)) k/f için güçlü bir öncül verebilir. | [issue listesi](https://github.com/dk-kim/CAFE_codebase/issues) |

Not: Başka bir Café çalışması bulamadım; "multi-view/kalibrasyon" odaklı 2025–2026 devam çalışması çıkmadı (arama sonucu, kapsamlı değil).

## 3. Yerel veride bulduklarım (ölçümler)

### 3.1 Üç sekans var ve kameralar sekanslar arasında oynamış

`data/cafe_rt/sequences/` altında mekân E için **E_s01 (klip 23–31), E_s02 (324–332), E_s03 (130–138)**, hepsi cam13–16, 309–315 kare,
≈60 s. Üç sekansın hepsinde Queueing/Ordering etiketli satırlar var (E_s01: 1450/481, E_s02: 455/874, E_s03: 484/0; `meta/sequences.csv`), yani
ayakta/yürüyen kişi her sekansta bulunuyor (E_s02 cam15 kare 150'de ve E_s03 cam13 kare 150'de ayakta kuyruk gördüm), ama etiketlerde "Individual" (çoğu oturan) baskın. Her sekans için SIFT +
RANSAC ile statik arka plan karşılaştırması yaptım.

| Kamera | Sekans içi kayma (kare vs medyan arka plan) | E_s01→E_s02 kayma | E_s01→E_s03 kayma | Homografi sonrası kalıntı medyanı |
|---|---|---|---|---|
| cam13 | 0,19–0,21 px | 1,3 px | 0,4 px | hesaplamadım (kayma zaten ≈1 px) |
| cam14 | 0,22–0,28 px | **110 px** (dx −108) | **106 px** (dx −103) | 1,06 / 1,35 px |
| cam15 | 0,18–0,20 px | 11,5 px | 10,1 px | 0,46 / 0,42 px |
| cam16 | 0,22–0,28 px | **62 px** (dy −57) | **92 px** | 0,51 / 0,83 px |

Yorum **[ölçüm + yorum]**: (a) kameralar sekans içinde rijit (EIS/titreme yok); (b) sekanslar arasında kameraların bazıları yeniden
yönlendirilmiş (cam14 ≈ 8–10° pan eşdeğeri (f'e bağlı, tahmin), cam16'da E_s03'te ayrıca ≈2° roll); homografi kalıntısının 1,4 px altında olması merkezin
değişmediğini, yani saf dönme olduğunu gösteriyor; (c) mobilya yerleşimi aynı görünüyor (masalar aynı yerde, yalnız sandalyeler/kişiler değişiyor).
Sonuçlar: kalibrasyon **sekans başına** geçerli, ama sekanslar arası aktarım homografiyle ≈1 px hata ile yapılabilir. Bu, E_s02/E_s03'ü
tamamen bağımsız bir test seti yapar. Kaynak: `scratchpad/same_camera_check.py`, `same_camera_check2.py`, `within_seq_stability.py`.

### 3.2 Arka plan görüntülerinde hangi yapı hangi kamerada görünüyor (gözlem, elle bakarak)

| Yapı | cam13 | cam14 | cam15 | cam16 | Not |
|---|---|---|---|---|---|
| Orta masa (üstünde 2 telefon, 3 şeker kâğıdı) | orta | orta-sağ | orta-üst | sol-orta | Dört köşe ve 6+ üst nesne dört kamerada da var; masa ayaklarının 2–3'ü her kamerada görünüyor |
| Uzun çıtalı masa (nişin önü) | küçük/uzak | küçük/uzak | sol ön | sağ orta | |
| Küçük katlanır masalar (perde tarafı, pencere tarafı) | var | var | var | var | Yükseklikleri farklı olabilir |
| Buzdolabı (BELLE) | ön plan sol | yok | arka orta | sol | Tepe köşeleri ve dikey kenarlar |
| Ayaklı vantilatör | var | var | yok | var | Taban zemin teması, direk dikey |
| Paravanlar (beyaz/siyah) | siyah panel (paravanın arka yüzü olabilir, doğrulanmadı) | var | sol büyük | sol büyük | Taban çizgisi zeminde; üst ve dikey kenarlar |
| Niş/bank (ahşap çerçeve) | sağ üst | sol üst | sol alt köşe | sağ kenar | Ön kenar zemin çizgisi |
| Beyaz sıvalı duvar + raf | var | kenar | kenar | var | Duvar-zemin çizgisi, raf yatay |
| Perde | var | kenar | sağ | orta | Alt kenar zemin çizgisi |
| Pencere ızgarası | yok | yok | var | var | Çok sayıda dikey/yatay çizgi |
| Işık sehpaları, CCTV kubbesi (nişte) | var | var | var | kenar | |

Değerlendirme: zemin *noktası* paylaşımı sınırlı olsa da zemin *çizgisi* (paravan tabanı, niş ön kenarı, duvar tabanı) üç-dört
kamerada görünüyor. Çizgi eşlemesi iki kameranın aynı fiziksel noktayı görmesini gerektirmez; yalnızca aynı doğrunun farklı
parçalarını görmesi yeter. Bu, mevcut denemelerde (nokta ağırlıklı) kullanılmamış görünüyor (varsayım; progress.md dosyası depoda yok).

### 3.3 Lens, odak ve kaçış noktaları (ön ölçümler)

Düzeltilmiş (k = −0,26) arka planlarda LSD ile çizgi çıkarıp RANSAC ile kaçış noktaları buldum (`vp_probe.py`).
- Her kamerada baskın **dikey kaçış noktası** görüntünün altında ve neredeyse aynı sütunda: cam13 (1109, 2089), cam14 (1132, 2424),
  cam15 (1076, 1936), cam16 (961, 1904) px. Horizon görüntünün üstünde (y ≈ 60–240). Yani dört kamera benzer eğimle (kabaca 20–35° aşağı, tahmin) bakıyor ve roll küçük.
- Dik üç kaçış noktasından odak: k ile birlikte çok değişiyor.

| k | f cam13 | f cam14 | f cam15 | f cam16 | Kamera içi dağılım | Kameralar arası dağılım |
|---|---|---|---|---|---|---|
| −0,18 | 922 | 1038 | 937 | 980 | %8,1 | %4,6 |
| −0,26 (mevcut) | 734 | 846 | 704 | 779 | %5,8 | %7,0 |
| −0,30 | 683 | 777 | 652 | 721 | %3,5 | %6,5 |
| −0,34 | 656 | 694 | 633 | 654 | %2,8 | %3,4 |
| **−0,38** | 601 | 619 | 576 | 599 | **%1,8** | %2,5 |
| **−0,42** | 555 | 551 | 530 | 545 | %2,8 | **%1,8** |
| −0,46 | 509 | 478 | 463 | 491 | %4,3 | %3,5 |
| −0,50 | 447 | 442 | 415 | 435 | %6,1 | %2,8 |

("Kamera içi dağılım": aynı kameranın üç dik kaçış noktası çiftinden çıkan f'lerin göreli sapması. Odak, düzeltilmiş piksel biriminde.)

- k ≈ −0,34…−0,42'de dört kameranın f'i birbirinden yalnızca %1,8–3,4 sapıyor (k = −0,26'da %7); bu, hepsinin aynı lens/mod olduğu varsayımını destekliyor.
- Dik üçlünün tutarlılığı k ≈ −0,38…−0,42'de en iyi. Bununla birlikte çizgi-düzlüğü taraması (Canny parçaları, en düz %25'in RMS'i) −0,24…−0,40
  arasında 0,3–0,45 px ile düz (kamera başına en iyi k: −0,36, −0,24, −0,36, −0,28), yani k'yı ayıramıyor. Sekanslar arası saf-dönme
  homografisinin kalıntısı da k'ya karşı düz (en iyi k −0,20…−0,48 arası gürültülü), ve dönme homografisinden çıkan f(k) eğrisi kaçış
  noktası f(k) eğrisiyle neredeyse paralel (oran 1,03–1,09), yani k hakkında bağımsız bilgi vermiyor. Sonuç: **k kesin bilinmiyor;
  k ∈ [−0,45, −0,20] aralığı serbest parametre olarak BA'ya girmeli.** Bu, bir tek görüntüde odak ile radyal bozulmanın ayrılamadığı
  bilgisiyle uyumlu ([Antunes ve ark., CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Antunes_Unsupervised_Vanishing_Point_CVPR_2017_paper.html)).
- k = −0,40 ile düzeltilmiş cam15/cam13 görüntülerinde paravan üst kenarı, pencere ızgarası ve masa kenarları gözle daha düz
  (k = −0,26 ile paravan üst kenarı kemerli kalıyor). Bu görsel izlenim yukarıdaki sayıyla aynı yönde, ama ölçüt değil.
- Tek masanın dört köşesinden odak: cam15'te orta masa için 4 köşeden dikgenlik koşulu f ≈ 555 px, "1,4×0,8 m masa" varsayımıyla eşit-norm
  koşulu f ≈ 1069 px verdi (k = −0,26) **[ölçüm]**. İki sayı çok farklı: tek küçük dikdörtgen kötü koşullu, masa boyutu da bilinmiyor.
  Odak tek masadan değil, çok sayıda kısıtla tahmin edilmeli.

### 3.4 Duyarlılık: hangi parametre hatası zeminde ne kadar yer değiştirir (sentetik)

Kamera yüksekliği 2,3 m, bakış 30° aşağı, f = 650 px (düzeltilmiş piksel), zemin noktaları 2–9 m uzaklıkta (221 nokta) **[ölçüm: sentetik, `error_propagation2.py`]**.
Her hata tek başına, diğer parametreler doğru varsayılarak:

| Parametre hatası | Zemin konum hatası: medyan / %90 / en çok |
|---|---|
| eğim (pitch) 1° | 0,23 / 0,47 / 0,55 m |
| eğim 2° | 0,45 / 0,89 / 1,03 m |
| roll 2° | 0,18 / 0,37 / 0,53 m |
| yaw 2° (dikey eksen etrafı) | 0,20 / 0,28 / 0,31 m |
| odak +%10 | 0,29 / 0,62 / 0,85 m |
| kamera yüksekliği +%5 | 0,28 / 0,40 / 0,45 m |
| 12 iyi dağılmış zemin noktasından doğrudan homografi, tıklama gürültüsü 2 px | 0,02 / 0,06 m (medyan / %90) |
| aynısı, gürültü 5 px | 0,06 / 0,17 m |

Çıkarım: (i) parametreleri bağımsız öncüllerle (tek-görüntü tahmini, VP, GeoCalib) kurmak 0,3–1 m hata üretir, 1° eğim ya da %5 yükseklik
hatası bile yetmez; (ii) veriye doğrudan uyan homografi çok daha iyi, fakat yalnızca noktaların kapladığı zarf içinde. Birleşik BA, parametreleri
veriye *birlikte* uydurur; hatalar ilişkili olduğundan yukarıdaki bağımsız hatalardan çok daha küçük kalır, zarfın dışında ise büyür.
(iii) k hatası: −0,26 yerine −0,34 doğruysa en iyi homografiye hizalamadan sonra bile medyan 9 px, en çok 49 px; −0,40 doğruysa medyan 15 px, en çok 87 px
(`k_mismatch_cost.py`). Homografi tabanlı yöntemler lens hatasını soğuramaz.

## 4. "Kamerayı ayrı ayrı ortak plana bağla" fikrinin değerlendirmesi

- **Doğru:** H_13→15 = H_15→plan⁻¹ · H_13→plan. Ortak zemin noktasına gerek yok. Pairwise H_ij ayrıca plan ölçeğinden bağımsız (piksel→piksel).
- **Şart:** H_c→plan'lar *aynı fiziksel düzleme ve aynı metrik çerçeveye* bağlı olmalı. Bu bağı kuran şey kameraların ortak gördüğü bir şey olmak zorunda; seçenekler:
  1. Herhangi bir yükseklikte ortak 3B noktalar (masa köşesi, fan, buzdolabı, nişin köşesi) → 3B model (K, R, t) → zemin düzlemi. **Zemin noktası şart değil.**
  2. Ortak paralel düzlemler (masa üstü) + dikey homoloji ile zemine inme (tek-görüntü metrolojisi).
  3. Ortak yönler (Manhattan eksenleri, dikey): dönmeyi bedava verir; geriye yalnız öteleme (kamera başına 3) kalır.
  4. Ortak öncüller: masa yüksekliği, boy, gravite → ölçek ve düzlem konumu.
- **Neden doğrudan ikili zemin yöntemi (mevcut) zayıf:** cam13/14↔cam15/16 arasında paylaşılan zemin noktası az, nokta dağılımı dengesiz, ayrıca lens hatası ve etiket gürültüsü var.
  3B yaklaşım aynı görüntülerden çok daha fazlasını kullanır (sahnedeki yapıların çoğu zeminde değil, masa/dolap/duvar/paravan üzerinde).
- **Uyarı (karşı-kamera geometrisi) [tahmin]:** zıt bakan iki kamerada üçgenleme açısı taban çizgisi üzerindeki noktalar için dejenere (γ→180°); iyi koşullu noktalar taban çizgisinden
  yanal uzakta (γ ≈ 60–120°). Landmark'lar odanın yanal bölgelerinden de seçilmeli (orta masa tek başına yetmez). Düzlem üstünde (zemin) homografi tahmini bu dejenereliğe
  doğrudan duyarlı değil, çünkü nokta konumları genel; 3B landmark'larda ise geçerli (tahmin, kanıtlanmadı).

## 5. Yaklaşımlar (en gerçekçiden başlayarak)

Sıralama ölçütü: saha erişimsiz çalışma, kanıt gücü, bu veride uygulanabilirlik, doğruluk potansiyeli, efor. Efor "gün" **[tahmin]**.

| Sıra | Yaklaşım | Zemin doğruluğu hedefi (zarf içi) | Efor | Rol |
|---|---|---|---|---|
| A1 | Manhattan başlatmalı çok kameralı BA (landmark + çizgi, ortak iç parametre) | 0,15–0,30 m [tahmin] | 5–7 gün | **Ana yol** |
| A2 | Masa düzlemi zinciri + dikey homoloji | 0,2–0,3 m (zemine inince) [tahmin] | 2–3 gün | MVP ve yedek |
| A3 | Yoğun eşleştirme / 3B temel modeller | tek başına 0,5–1 m (pose hatası 2–5°) [tahmin] | 1–3 gün | Başlatıcı ve çapraz kontrol |
| A4 | İnsanı kalibrasyon nesnesi yapmak | kroki: 9–54 px [proje]; CasCalib: 138 mm, 1,82° (başka veri) | 2–3 gün | Doğrulama ve zayıf kısıt |
| A5 | Tek görüntü öncülleri (GeoCalib, MoGe-2, …) | bağımsız hata 0,3–1 m (Bölüm 3.4) | 0,5–1 gün | Başlangıç ve makullük |
| A6 | Yazar kalibrasyonu / saha | yok / kapsam dışı | n/a | Elendi |

### A1. Manhattan başlatmalı, paylaşılan iç parametreli çok kameralı BA (landmark + çizgi) — ÖNERİLEN

**Nasıl çalışır.** (1) Ortak (k, f) çizgi düzlüğü + kaçış noktası dikliği + (varsa) sekanslar arası dönme kısıtından tahmin edilir. (2) Her kameranın dönmesi üç dik kaçış
noktasından (dikey + iki yatay oda ekseni) çıkar; eksen etiketleri masa/duvar yönleriyle kameralar arası eşlenir. (3) 40–60 statik landmark (z = 0 zemin teması, z = masa üstü,
dikey çiftler, serbest noktalar) ve zemin/duvar çizgileri dört kamerada elle işaretlenir. (4) Dönme bilindiğinde öteleme ve 3B nokta doğrusal çözülür
([Sinha ve ark. 2010](https://rd.springer.com/chapter/10.1007/978-3-642-35740-4_21): rotasyonlar kaçış noktalarından, ardından doğrusal öteleme/yapı, en sonda BA); alternatif
başlatma: doğrulanmış cam15–16 çiftinden üçgenleme + cam13/14 için PnP. (5) Robust BA: f, k ortak; kamera başına R, C; landmark 3B; z = 0, masa yüksekliği, dikeylik, Manhattan
dikliği kısıt/öncül olarak. (6) Zemin düzlemi, kameralar ve H_i(z) = K [r1 r2 (z r3 + t)] elde edilir; F_ij analitik türetilir.

**Neden bu veri için çalışmalı.** Zıt bakan geniş açılı kameralarda en zor şey ilişkisel dönmeyi eşleşmelerden bulmak; Manhattan kaçış noktaları bunu eşleşmesiz verir. Zemin noktasına
bağımlılık kalkar (herhangi yükseklikteki landmark kullanılır). Orta masa ve çoğu landmark görüntünün orta bölgesinde (3.2). Çizgi gözlemleri ortak nokta istemez. Dört kamera aynı lensi
paylaşıyor gibi görünüyor (3.3), bu f ve k'yı güçlü sınırlar.

**Girdi.** Var: 4 arka plan (3 sekans), yaklaşık lens, doğrulanmış cam15–16 çifti (bağımsız test), `tests/data/e_s01_identities.json` ve güvenilir ReID kümeleri (held-out), tablo
eşlemesi. Yok: iç parametreler (f, k), landmark eşleşmeleri (tıklanacak), mutlak ölçek (öncül).

**Beklenen doğruluk.** Bu kurulum için yayımlanmış sayı yok. Hedef (zarf içinde): landmark yeniden izdüşümü medyan ≤ 3 px, zemin konumu 0,15–0,30 m **[tahmin; Bölüm 3.4'ten türetildi]**. Zarf dışında hızla kötüleşir.
Yakın kanıtlar: (i) WILDTRACK ([Chavdarova ve ark.](https://arxiv.org/abs/1707.09299)) ekstrinsikleri elle işaretlenmiş karşılıklı noktalar + 3B ölçümler üzerinden Ceres BA ile kurdu (bizde ölçüm yok, öncül var);
(ii) [Hägerlind ve ark. 2025](https://arxiv.org/abs/2512.15608) 3–10 geniş-taban çizgili rijit kamerayı (adli gözetim kaydı dahil) iç/bozulma/dış parametreler için BA ile çözüyor; kodu bulunamadı.

**Efor.** 5–7 gün: lens/VP aracı 1, landmark aracı + etiketleme 1,5–2, BA 1,5, doğrulama 1–1,5, entegrasyon 1.

**Araçlar.** OpenCV (Apache-2.0; `createLineSegmentDetector`, `findHomography`, `solvePnPRansac`, `USAC_MAGSAC`), SciPy `least_squares` (robust kayıp: Cauchy), isteğe bağlı
[pycolmap/COLMAP](https://github.com/colmap/colmap) (new BSD; özel eşitlik kısıtları için uygun değil, yalnız karşılaştırma), kaçış noktası için
[gravite öncüllü VP tahmini](https://arxiv.org/abs/2308.10694) (kod: cvg/VP-Estimation-with-Prior-Gravity, lisansı doğrulanamadı) ve gravite için
[GeoCalib](https://github.com/cvg/GeoCalib) (kod Apache-2.0, ağırlıklar CC-BY-4.0). Bölünmüş çizgi tespiti: DeepLSD (lisansı doğrulanamadı), M-LSD (bir PyTorch uygulaması Apache-2.0).

**Riskler.** Lens modeli (k, k2) yetersiz kalırsa kenar landmark'ları sistematik kayar; yanlış landmark eşlemesi (zıt yüzlerden aynı köşeyi bulma); cilalı zeminde yansımalar; tüm landmark'ların taban çizgisine yakın kalması;
çizgilerin kısmen örtülmesi; k–f bağlılığı (BA'da profil çıkarılmalı).

### A2. Masa düzlemi zinciri + dikey homoloji (tek-görüntü metrolojisi) — MVP ve yedek

**Nasıl çalışır.** Masa üstleri koplanar (yaklaşık aynı yükseklik). Her kamerada 4–5 masanın köşeleri ve üstündeki nesneler işaretlenir; böylece masa düzlemi için *tüm kamera çiftleri* arasında homografi ve ortak bir "masa planı" kurulur
(mevcut araçtaki tabletop modu ve `fit_tabletop` bunu cam15–16 için zaten yapıyor, masa hataları 0,6–6,8 px). Zemine ya da başka bir yüksekliğe inmek için dikey kaçış noktası + yatay çizgi (horizon) + masa/kamera yüksekliği oranı gerekir
(Criminisi'nin paralel düzlem ilişkisi: [Single View Metrology](https://www.microsoft.com/en-us/research/publication/single-view-metrology-4/)). Normalize edilmiş H'ler için H(z) = H₀ + z·K[0 0 r3] z'de doğrusal; pilot bunu 1,8 çarpanıyla yaklaşık yapmıştı.

**Neden çalışmalı.** Masa köşeleri keskin, görüntünün ortasında, nadiren örtülü; birden çok masa odaya yayılı olduğundan homografi interpolasyonla (ekstrapolasyon değil) kurulur. Zemin noktası gerekmez.
**Neden zayıf.** Zemin için kamera yüksekliği oranı (h_masa/H_kamera ≈ 0,3 [tahmin]) gerekir; oran %10 yanlışsa zemin konumu radyal olarak ≈%4 ölçeklenir, yani 5–7 m'de 0,2–0,3 m. Masaların yükseklikleri farklı olabilir; tek küçük dikdörtgenden odak kötü koşullu (3.3). Aynı masa düzlemi ancak oturan kişilerin elleri/kolları için doğrudan anlamlı.

**Girdi.** Var: tabletop aracı, görüntüler. Yok: dikey VP/odak/yükseklik oranı (A1'in 1–2. adımları sağlar).
**Beklenen doğruluk.** Masa düzleminde pilot: 0,6–6,8 px (sınır 12 px) [proje]. Zemine indirgemede 0,2–0,3 m [tahmin].
**Efor.** 2–3 gün. **Araçlar:** mevcut `tools/homography_tool.py` (mod 3), `src/epipolar.py`. **Risk:** tabla yükseklik farkı, kamera yüksekliği oranı belirsizliği.
Not: A2, A1'in alt kümesi olarak düşünülebilir; ayrı sıralanmasının nedeni ilk 2–3 günde sonuç verebilmesi ve A1 başarısız olursa bağımsız çalışabilmesi.

### A3. Yoğun eşleştirme ve 3B temel modeller (RoMa+COLMAP, MASt3R-SfM, VGGT-Ω, π³/π³X, MapAnything, Depth Anything 3) — otomatik başlatıcı ve çapraz kontrol

**Nasıl çalışır.** Dört düzeltilmiş arka plan (orta kırpım) modele verilir; model göreli pozları ve yoğun nokta haritasını tahmin eder; zemin düzlemi nokta bulutuna RANSAC ile uydurulur, ölçek masa yüksekliğiyle verilir ve
H_i bu düzlemden türetilir. Alternatif klasik hat: RoMa yoğun eşleşmeleri + pycolmap (Hägerlind ve ark. bunu paylaşılan iç parametreler ve iki radyal terimle yapıyor). MapAnything ve π³X isteğe bağlı iç parametre/poz/derinlik
koşullaması kabul ediyor; A1'in f,k tahmini ve doğrulanmış cam15–16 pozu girdi olarak verilip cam13/14'ün çözülmesi mümkün.

**Neden belirsiz.**
- DUSt3R yazarları ≈180° ayrık bakışlarla başa çıktığını nitel olarak söylüyor, sayı vermiyor ([DUSt3R](https://arxiv.org/abs/2312.14132)). Örtüşmesiz çiftlerde VGGT'nin dönme hatası (MRE) 31,6°, RA15 %33,8 [kaynak: [Emergent Extreme-View Geometry](https://arxiv.org/abs/2511.22686), UnScenePairs]; bizde örtüşme var ama zıt yüz görünümleri var.
- Geniş bakış yayında VGGT ve Pi3X çöküyor: bir dış mekân sahnesinde VGGT F-skoru %77,5 (30°) → %10,0 (180°); VGGT-Ω %81–89'da kararlı [kaynak: [When Wider Views Fail](https://arxiv.org/abs/2609.24839); yalnız dış mekân, referans da VGGT-Ω'dan üretilmiş].
- Güçlü bozulma: fisheye setlerinde VGGT AUC@30 %20,7–44,6, Wid3R %68–75 [kaynak: [Wid3R](https://arxiv.org/abs/2602.05321)]; düzeltme (undistort) çevre kaybı/uzama getiriyor ([Fisheye3R](https://arxiv.org/abs/2603.28896)). Bizim bozulma orta düzeyde ama düzeltilmiş görüntünün çevresi çok gerilmiş (3.3).
- Çok kameralı kalibrasyon makalesinde dominant düzlem ve düşük doku başarısızlık nedeni olarak sayılıyor; bizim zemin tam bu türden.
- Düşük örtüşmede modellerin güvenle yanlış geometri üretebildiği bildirilmiş (arXiv 2605.18754; yalnız arama özetini okudum).
- Kalibrasyonsuz MTMC çalışması: AI City 2024'te VGGT-1B ile HOTA %53,13; kalibrasyon kullanan en iyi %71,94; kendi ablasyonunda yalnız görünüş AssA 93,1, yalnız geometri 79,5 [kaynak: [Veng ve ark. 2026](https://arxiv.org/abs/2607.22731)]. Yani temel-model geometrisi görünümden iyi değil; kod yok.

**Girdi.** Var: görüntüler. Yok: ağırlıklar (bu araştırmada indirilmedi). GPU belleği sınırda olabilir: VGGT-Ω yazarları 624×416'da 1 kare için ≈6 GB, 500 kare için ≈43 GB (A100) veriyor; 6 GB'lık bir RTX 4050 için (VRAM'i doğrulamadım) 4 kare bile zorlayabilir, çözünürlük düşürmek ya da CPU gerekebilir.
**Beklenen doğruluk.** Genel kıyaslarda yüksek (RealEstate10K AUC@30: VGGT 77,3, π³ 87,1 [kaynak: extreme-view makalesi]) ama bu geometri için zemin hatası 2–5° pose hatasında 0,5–1 m olur (3.4). Doğrudan kullanılmamalı; A1'e başlatıcı ve landmark önericisi (yoğun eşleşmelerden aday çiftler, insan onaylar).
**Efor.** 1–3 gün deneme. **Kabul sınavı:** önce doğrulanmış cam15–16 çiftinin göreli pozunu (F ve H) doğru verip vermediğine bak; veremiyorsa cam13/14 sonucuna güvenme.

**Lisans ve erişim.** MASt3R: kod CC BY-NC-SA 4.0, ağırlıklar ek veri lisansları (ticari değil) — [repo](https://github.com/naver/mast3r). VGGT: orijinal ağırlıklar ticari değil; ticari kullanıma
[VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial) (vggt-aup-license; metni okumadım). VGGT-Ω: kod MIT, ağırlıklar HuggingFace'te erişim talebiyle ([repo](https://github.com/facebookresearch/vggt-omega); ağırlık lisansı doğrulanamadı).
π³/π³X: kod BSD-3, ağırlıklar CC BY-NC 4.0 ([repo](https://github.com/yyfz/Pi3)). MapAnything: varsayılan CC BY-NC 4.0, Apache-2.0 sürümü ayrı ([arXiv](https://arxiv.org/abs/2509.13414), [Apache ağırlıkları](https://huggingface.co/facebook/map-anything-apache-v1)).
Depth Anything 3: Small/Base Apache-2.0, Large/Giant/Nested CC BY-NC 4.0 ([arXiv](https://arxiv.org/abs/2511.10647), [PyPI](https://pypi.org/project/depth-anything-3/)). RoMa: kod MIT; RoMa v2: kod MIT, DINOv3 özel lisans ([RoMa](https://github.com/Parskatt/RoMa), [RoMaV2](https://github.com/Parskatt/RoMaV2)).
LightGlue: Apache-2.0, SuperPoint ağırlıkları kısıtlayıcı lisansta ([repo](https://github.com/cvg/LightGlue)). Araştırma/ders projesi için NC lisanslar sorun olmayabilir; ticari amaç varsa elenir.

### A4. İnsanı kalibrasyon nesnesi yapmak (ayak/baş–ayak, senkron iskelet, çok sekans) — doğrulama ve zayıf kısıt

**Nasıl çalışır.** Yürüyen/ayakta kişilerin baş–ayak çiftleri dikey kaçış noktasını ve horizonu verir, ortalama boy ölçek öncülüdür (Lv, Zhao, Nevatia, IEEE TPAMI 28(9):1513–1518, 2006, URL bulamadım; [Liu, Collins, Liu 2011](https://www.bmva-archive.org.uk/bmvc/2011/proceedings/paper117/paper117.pdf) boy dağılımı). Senkron çok kameralı iskelet noktaları kamera pozlarını verir: [Takahashi ve ark. 2018](https://openaccess.thecvf.com/content_cvpr_2018_workshops/w34/html/Takahashi_Human_Pose_As_CVPR_2018_paper.html), [CasCalib](https://arxiv.org/abs/2405.06845), [Lee ve ark. 2025](https://arxiv.org/abs/2502.12546), [Garau ve ark. 2020](https://link.springer.com/article/10.1007/s11554-020-01002-w), [Choi ve ark.](https://arxiv.org/abs/2412.19089).

**Neden bu veri için zayıf.** CasCalib yalnız ayakta duran kişileri kullanıyor (oturanlar elenir), tek görüntü odak hatası ortalama ≈%11 (0,66–18,4), Terrace'ta 138 mm ve 1,82° (senkron), iki görüş "yetersiz kısıt",
geniş taban çizgisi denenmemiş [kaynak: CasCalib HTML]. Bizde üç sekansta da kuyruk/sipariş sahneleri var (Bölüm 3.1) ama çoğu kişi oturuyor, süre toplam ≈3 dakika ve 5 FPS. Mevcut deneme de bunu gösteriyor: kişi ayaklarından kurulan homografi cam16'da 9–54 px hata verdi.
Etiket gürültüsü (ayak noktası) 10–30 px düzeyinde ve zemin kapsamı dengesiz.

**Neresi değerli.** (a) *Doğrulama:* A1'in hiçbir aşamasında kullanılmayan, ReID ile doğrulanmış kişi çiftleri held-out test setidir. (b) Zayıf kısıt: dikey VP ve yükseklik oranı için baş–ayak çiftleri; (c) E_s02/E_s03 aktarımıyla veri 3×.
**Girdi.** Var: izler, ReID kümeleri, E_s01 etiketleri (7 kişi, 19 görünüm). Yok: E_s02/E_s03 etiketleri (yarım gün elle etiketleme).
**Efor.** 2–3 gün. **Risk:** ReID'e bağımlılık (döngüsel), seyrek örnek.

### A5. Tek görüntü öncülleri (GeoCalib, MoGe-2, UniDepthV2, Depth Pro, Metric3D) — başlatma ve makullük kontrolü

**Nasıl çalışır.** Her kamera için ayrı ayrı gravite/odak/bozulma ([GeoCalib](https://github.com/cvg/GeoCalib): pinhole, simple_radial, radial, simple_divisional) ve metrik derinlik/nokta haritası ([MoGe-2](https://arxiv.org/abs/2507.02546)) tahmin edilir; zemin düzlemi RANSAC ile bulunur, kamera yüksekliği ve eğimi çıkar.
**Neden tek başına yetmez.** Hatalar kameralar arasında ilintisiz ve tablo 3.4'e göre bağımsız hata bile 0,3–1 m yapar. GeoCalib eğim AUC@1°/5°/10°: %55/77/86 (LaMAR), FoV AUC@1°/5°/10°: %19/42/60 [kaynak: GeoCalib README]. MoGe-2 metrik nokta haritası Rel hatası NYUv2'de %4,4, iBims-1'de %5,6; 7 veri kümesi ortalaması %8,2 (UniDepthV2 %10,1; Depth Pro %13,7); GT iç parametreler olmadan metrik derinlikte %7–14 [kaynak: MoGe-2 Tablo 2/B.4]. Veri kümeleri doğrusal (pinhole) görüntü; bizim düzeltilmiş geniş açı görüntülerine aktarımı bilinmiyor.
**Girdi.** Var: düzeltilmiş görüntüler (GT iç parametre yok; modeller pinhole görüntüde eğitilmiş). Yok: kalibrasyon GT'si, kamera arası ölçek bağı.
**Kullanım.** A1'e başlangıç f/eğim/yükseklik, bağımsız ölçek öncülü (ölçek ± %5–15) ve makullük kontrolü (BA sonucu bu tahminlerle ±%15–20 içinde mi). **Efor:** 0,5–1 gün. Lisans: GeoCalib kod Apache-2.0/ağırlık CC-BY-4.0; MoGe-2 kod MIT.

### A6. Dış kaynak ve saha (elendi)

Yazarların kalibrasyonu yok (Bölüm 2). Saha erişimi kullanıcı tarafından kesin olarak kapatıldı; ArUco/şerit metre bu raporun kapsamında değil.

### Diğer veri kümeleri kalibrasyonu nasıl çözüyor (karşılaştırma)

| Veri kümesi | Yöntem | Ders |
|---|---|---|
| [WILDTRACK](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) | İç: OpenCV `calibrateCamera`, dama çember ızgarası (3 radyal terim). Dış: elle işaretlenmiş karşılıklı noktalar, zeminden elle ölçülmüş 3B noktalar, ortak görünen büyük satranç tahtaları, Ceres BA; yayında bozulması giderilmiş pinhole | Hepsi saha ölçümü ve hedef gerektiriyor |
| [MMPTRACK](https://arxiv.org/abs/2111.15157) | Kameralar kalibre; 3B izler görünümlere izdüşürülerek etiket üretiliyor | Kalibrasyon dosyalarının yayımlandığını doğrulayamadım |
| [AI City 2024 Track 1](https://arxiv.org/abs/2404.09432) | Sentetik; kamera matrisleri veriliyor; kazananlar GT matrisleri kullandı | Kalibrasyonsuz VGGT yaklaşımı 53,13 vs 71,94 HOTA (Veng ve ark.) |

Gerçek veri kümelerinin tümü saha hedefi/ölçümüne dayanıyor. Bizim durumumuza en yakın örnek, hedefsiz çözülen adli gözetim/hayvan davranışı kurulumları (Hägerlind ve ark.).

## 6. Önerilen boru hattı (adım adım)

Yeniden kullanılacak dosyalar: `tools/calib_assist.py` (background, lens, crops, plan), `tools/homography_tool.py` (arayüz kalıbı, JSON şeması, tabletop modu), `src/lens.py` (API korunur,
k kamera başına ve isteğe bağlı ikinci terim eklenir), `src/floor_plan.py` (tüketici; JSON'a model-türevli fit/check noktaları yazılır), `tools/build_plan.py` (`spread`, küme→kare noktaları: held-out setini üretmek için),
`src/epipolar.py` + `src/rig.py` (F ve rig; `load_rig`'in 29 Kasım'da kaldırılan dört kameralı sürümü canlandırılır). Yeni betikler (öneri adları): `tools/calib_lines.py`, `tools/landmark_tool.py`,
`tools/bundle_calib.py`, `tools/validate_calib.py`, `tests/test_bundle_calib.py` (sentetik sahnede parametre geri kazanımı).

**Adım 0 (0,5 gün): Veri ve sekans kaydı.** `calib_assist.py background` ile E_s01, E_s02, E_s03 medyan arka planları (şu an yalnız E_s01 çıktısı var). Her kamera için E_s0x→E_s01 homografisi (SIFT+MAGSAC, düzeltilmiş koordinatta).
*Kapı:* kalıntı medyan ≤ 2 px (ölçtüğüm 0,4–1,4 px).

**Adım 1 (1 gün): Ortak lens ve odak.** Dört kamera (ve E_s02/E_s03) çizgi kümesi havuzlanır. Maliyet = çizgi düzlüğü (özellikle r > 0,7) + dört kameranın dik kaçış noktası kalıntısı + ufuk–nadir ilişkisi
(f² = (y_v − c_y)(c_y − y_h)). (k, f) profili k ∈ [−0,50, −0,15] taranır; `scratchpad/vp_probe.py` ve `vp_k_sweep.py` başlangıç kodudur. Bölünmüş modeller denenir: tek terimli bölme (mevcut), iki terimli bölme, `cv2.fisheye` (4 terim); en basiti seçilir,
r > 0,7 bölgesinde RMS ≤ 0,5 px. GeoCalib çapraz kontrol (f ve eğim). *Kapı:* dört kameranın f'i ≤ %5 farklı; dik üçlü açı sapması ≤ 2°; aksi halde kamera başına ayrı f.
(Neden önce lens: Bölüm 3.3–3.4; lens hatası her yöntemin altını oyar.)

**Adım 2 (0,5 gün): Kamera dönmeleri.** Her kamerada üç dik kaçış noktası → R_i (gravite = dikey). Oda eksenleri: X = orta masa uzun kenarı, Y = kısa kenarı, Z = yukarı. Eksen/işaret eşlemesi görüntülere bakarak (masa ve duvar yönleri).
*Kapı:* cam15–16 göreli dönmesi, mevcut F'den (E = KᵀFK) çıkan dönmeyle ≤ 2° (bağımsız).

**Adım 3 (1,5–2 gün): Landmark ve çizgi toplama.** `landmark_tool.py`: 2×2 ızgarada dört görüntü, adlandırılmış landmark'ı birden çok kamerada tıkla, tür etiketi (F zemin, T masa üstü, V dikey çift, S serbest, L zemin çizgisi, D dikey çizgi). Hedefler:
her kamerada ≥ 15, her kamera çiftinde ≥ 8 ortak landmark, ≥ 3 yükseklik düzeyi (0, 0,45, 0,74, > 1,2 m), her kamerada görüntü bölgelerine yayılım (≥ 3 bölge), 8–12 zemin/duvar çizgisi, kamera başına ≥ 10 dikey çizgi.
Aday kaynakları: orta ve çıtalı masa köşeleri ve ayakları, masa üstü nesneleri, fan tabanı/başlığı, buzdolabı köşeleri, paravan taban köşeleri ve üst köşeleri, niş çerçeve köşeleri, CCTV kubbesi, raf, ışık sehpası ayakları, pencere ızgarası (cam15/16). Elle işaretlenen her çifti `calib_assist.py crops` ile yan yana kırpıntıda doğrula.
A3'ten (yoğun eşleşme) gelen adaylar yalnız öneri olarak kullanılabilir. Hareket eden/örtülü ve yansımalı (parlak zemin) noktalardan kaçın. *Kapı:* kapsama koşulları sağlandı.

**Adım 4 (1,5 gün): Başlatma ve BA.** Başlatma: Adım 1–2'den K, R_i; öteleme + 3B nokta doğrusal çözülür (dönme bilindiği için); alternatif: cam15–16 üçgenleme + cam13/14 PnP (`solvePnPRansac`).
BA: değişkenler f, k (ortak), kamera başına R, C, landmark X_j; kalıntı ham pikselde (bozulmayı modelden geçirerek); Cauchy (c ≈ 3 px); F türü z = 0 sert, T türü z = h_masa ± 0,02 m (landmark başına h_masa serbest, masa başına ortak), V çiftleri aynı XY; çizgiler için nokta-doğru mesafesi; dik eksen kısıtı;
ölçek öncülleri: h_masa 0,74 ± 0,02, oturma 0,46 ± 0,02. k'yı çoklu başlangıçla (−0,20…−0,46) çöz, profil raporla. *Kapı:* uyum RMS ≤ 3 px, robust sonrası hiçbir landmark > 10 px, (k, f) Adım 1 ile ±%15 uyumlu.

**Adım 5 (1–1,5 gün): Doğrulama.** Bölüm 8'in tamamı. *Kapı:* tüm "zorunlu" eşikler. Geçmeyen kamera için Bölüm 9.

**Adım 6 (1 gün): Dışa aktarma ve entegrasyon.** `E_s01_plan.json` biçiminde (kamera başına k, image_size, `fit`/`check` model-türevli, plan ızgarası) çıktı; `load_plan` değişmeden çalışır. H_i(z) için z ∈ {0, 0,45 (oturma), 0,74, 1,2 (oturan omuz), 1,5 (ayakta baş)}.
F_ij ve rig'i `epipolar.py`/`rig.py` biçimine aktar. `--max-dist` eşiği 1,5 m yerine held-out dağılımının %95'i + pay ile belirlenir; kameralar arası hız sınırı (metre cinsinden) etkinleştirilir (şu an eksik). Belirsizlik haritasını eşik genişliği için kullan.
E_s02/E_s03'e aktarım: H_seq ile (Adım 0).

Toplam: 6–7 gün **[tahmin]**. Erken sonuç: Adım 3'teki T türü landmark'larla Adım 4 öncesi masa düzlemi mozaiği (A2) görsel kontrol sağlar: dört görüntüyü masa düzleminde ortak plana çevir; masa üstündeki nesneler çakışmalı.

## 7. Ölçek belirsizliği ve "tutarlılık > mutlak doğruluk" ilkesi

Ölçek yalnızca önceller ve tutarlı çoklu görüş geometrisinden gelir. Önceller (1σ değerleri **[tahmin]**):

| Öncül | Değer ve kaynak | Belirsizlik | Not |
|---|---|---|---|
| Masa yüksekliği | 73–76 cm ([IKEA kılavuzu](https://www.ikea.co.id/en/inspirations/ideal-dining-table-height)) | ±2 cm → ±%2,7 | Küçük katlanır/yan masalar farklı olabilir |
| Sandalye oturma yüksekliği | 45–48 cm (aynı kaynak) | ±2 cm → ±%4 | Katlanır sandalyeler değişken |
| Ayakta kişi boyu | Kore yetişkini 172,5 cm (erkek), 159,6 cm (kadın), Size Korea 8. araştırması, haber kaynaklı ([allkpop](https://www.allkpop.com/article/2022/03/the-average-height-of-men-and-women-in-korea-increased-by-this-much-since-1979), ikincil) | Karışık grup ort. ≈166 cm; N ≥ 8'de ±%1,5–2 + sistematik ±%3 | Anahtar noktadan "boy" için ek katsayı belirsizliği %3–5 |
| Masa üstü boyutu (1,4×0,8 m varsayımı) | Kroki bunu kullandı | ±%15 | Önerilmez |
| Kapı yüksekliği (cam14 mavi kapı) | ~2,0–2,1 m (kaynak bulunamadı) | ±%3 | Uzak ve kenar |

Birleşik (dikey öncüller baskın): 1σ ≈ %4–6, en kötü ±%15. Sağlamlık için her öncülü tek başına bırakıp (leave-one-prior-out) ölçeği yeniden çöz; yayılım = ampirik belirsizlik.
Bağımsız kontrol: kalibrasyon sonrası ayakta duran kişilerin boyunu geriye izdüşümle hesapla (fit'e katma); ortalama ≈1,6–1,7 m civarı ve masa-yüksekliği ölçeğiyle ≤ %10 uyumlu olmalı.

**Neyin mutlak ölçeğe duyarlı olduğu:**
- İkili homografiler H_ij ve epipolar F_ij: **ölçekten bağımsız** (piksel→piksel).
- Aynı kişinin kameralar arası plan mesafesi eşiği: yalnız *göreli* hatalar önemli; ölçek ortak olduğu için kameralar arası tutarlılığı bozmaz. Eşik metre cinsindeyse ±%10 ölçek, 1,5 m'yi 1,35–1,65 m yapar; gürültü ve konum hatası (0,2–0,5 m) bunun yanında baskın.
- Kameralar arası hız sınırı: mutlak ölçek ±%10 tolere edilir (eşiğin kendisi zaten kaba).
- Kamera başına *farklı* ölçek/yükseklik hatası ise tutarlılığı bozar (Bölüm 3.4: yükseklik +%5 → 0,28 m). BA'da ölçek tek ve ortak olduğundan bu hata türü yapısal olarak küçülür; tek-görüntü öncüllerle (A5) kameralar bağımsız ölçeklenirse büyür.

## 8. Doğrulama protokolü (ölçüm gerektirmez)

Z = zorunlu. Hepsi yalnız mevcut videolar ve kalibrasyonun kendi iç/dış kanıtlarıyla yapılır.

| # | Test | Nasıl | Kabul eşiği |
|---|---|---|---|
| V1 Z | Landmark çapraz doğrulama (birini dışarıda bırak, bir kamerayı dışarıda bırak) | Fit'e girmeyen landmark'ı yeniden izdüşür | medyan ≤ 6 px, %90 ≤ 15 px, en çok ≤ 22 px (projenin %1 köşegen sınırı); r > 0,8 bölgesi ayrı raporlanır, ≤ 30 px |
| V2 Z | Bağımsız çift testi (cam15–16) | Elle kurulmuş H ve F, BA'ya hiç girmez; yeni model cam16→cam15 için iki kontrol çiftini ve yedi uyum çiftini, F için altı kontrol noktasını tahmin eder | H kontrol ≤ 22 px (mevcut sınır), uyum çiftleri ort. ≤ 15 px; F kontrol ≤ 6 px. Kroki (9–54 px) geçilmeli |
| V3 | Çiftli bağımsız tahminlerde döngü tutarlılığı (BA'dan önce) | H₁₃→₁₅ · H₁₅→₁₆ · H₁₆→₁₃ ızgara noktalarıyla | ≤ 0,2 m (BA sonrası tanım gereği 0; teşhis amaçlı) |
| V4 Z | İnsan held-out testi | `tests/data/e_s01_identities.json` (7 kişi, 19 görünüm) ve güvenilir ReID kümeleri; E_s02/E_s03 için H_seq aktarımı ve yarım günlük etiketleme. Aynı kişinin farklı kameralardaki zemin/baş noktalarının plan mesafesi | aynı kişi: medyan ≤ 0,30 m, %90 ≤ 0,60 m (mevcut kroki: aynı küme 0,1–0,6 m, bir çift 1,36 m); farklı kişi dağılımı ayrıca raporlanır |
| V5 Z | Yapısal makullük | Masa üstü eş-düzlemlilik, ayakların dikeyliği, zemin düzlüğü, dik köşeler, kamera yükseklik/eğim aralığı, oturma yüksekliği tutarlılığı, ayakta kişi boyu kameralar arası | düzlük/eş-düzlem RMS ≤ 0,03 m; dikeylik ≤ 3°; kamera yüksekliği 1,8–3,5 m; boy farkı ≤ %5 |
| V6 | Ölçek tutarlılığı | masa-yüksekliği ölçeği ↔ boy-ölçeği ↔ oturma-yüksekliği | ≤ %10 fark |
| V7 | Yörünge makullüğü | Plan koordinatında hız ve kameralar arası el değiştirme sıçraması | yürüyüş hızı ≤ 2,5 m/s (5 FPS); devir noktasında sıçrama ≤ 0,5 m |
| V8 Z | Belirsizlik haritası | Landmark yeniden örnekleme (bootstrap, 30× %80 alt küme) ve tıklama gürültüsü (σ = 2 px) ile plan ızgarasında konum yayılımı | Kullanılabilir bölge: σ ≤ 0,3 m; dışı maskelenir ve eşik σ ile genişletilir |
| V9 | Görsel | Zemin ve masa düzlemi kuşbakışı mozaikleri (`calib_assist.py plan` genişletilmiş), masa üstü nesneleri çakışmalı; zemin dokusu/çizgileri sürekli | Gözle tutarlı; paravan taban çizgisi dört kamerada tek çizgi |

Durdurma kuralı: V2 ya da V4 cam13/14 için geçmiyorsa o kamerayı "geometriye kapalı" ilan et, Bölüm 9'a geç. Eşiklerin dayanağı: projenin mevcut kabul sınırları (22 px; 4,7 px; 12 px), kroki
performansı (0,05–0,19 m iç tutarlılık, 0,1–0,6 m aynı-küme), kişi omuz genişliği (~0,5 m) ve oturan kişiler arası tipik ≥ 0,6–0,8 m aralık ile tablo 3.4 duyarlılığı. Eşikler başlangıç önerisidir; V1–V2'nin ilk sonuçlarına göre revize edilebilir.

## 9. Başarısız olursa yedek planlar (sırayla)

1. **Çift başına epipolar F** (A1'in alt kümesi, K gerektirmez): her çift için ≥ 20 düzlemsel olmayan landmark ile F (mevcut `homography_tool.py --mode epipolar` ve `calibrate_fundamental`), k'yı çiftli bölme-modeli
   tahminiyle ([Fitzgibbon 2001](https://www.microsoft.com/en-us/research/?p=150608), [Kukelova ve ark. ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Kukelova_Efficient_Solution_to_ICCV_2015_paper.pdf)) birlikte çöz; üst vücut noktaları için nokta-çizgi mesafesi (cam15–16'da en çok 4,7 px). Zayıflık: epipol yakınında ayırt edicilik düşük; tek F kişiyi tek noktaya bağlamaz.
   Basit çözücülerin (örnekleme/ön-düzeltme) minimal radyal solver'lar kadar iyi olduğu bildirilmiş ([arXiv 2505.00866](https://arxiv.org/abs/2505.00866)); bizim ön-düzeltme yaklaşımımız bununla uyumlu.
2. **Masa düzlemi ilişkilendirmesi (A2)** yalnız oturan kişiler ve ortak masa kısıtı için; zemin yerine masa/omuz düzleminde iskelet noktalarıyla.
3. **Temel-model başlı nokta kaldırma** (Veng ve ark. gibi): VGGT-Ω/π³X ile baş noktasının 3B konumu, düşük ağırlık (≤ 0,3) ve ReID kapısı arkasında. Kanıt zayıf (AssA 79,5 vs 93,1).
4. **Yalnız geçen çiftlerde geometri:** cam15–16 çifti ve V2/V4'ü geçen diğer çiftler. Kalanlarda mevcut ReID + masa kısıtı + kaba kroki kuralı.
5. **Belirsizlik duyarlı eşik:** geometri eşiğini V8 haritasından türet; güvenilmez bölgede geometriyi devre dışı bırak.

## 10. Riskler ve açık sorular

- **Lens:** k ve k2 modeli yetersizse en büyük sistematik hata kaynağı olur; Adım 1 kapısı kritik. Kamera modeli bilinirse hazır profil tek hamlede çözebilir (yazarlara sormak ucuz).
- **Tıklama eşlemesi:** zıt yüzlerden aynı köşeyi bulma; çözüm: her çifti kırpıntıda doğrula, V1 dışlanan landmark'ları listele.
- **Zıt bakışta üçgenleme:** taban çizgisi üzerindeki noktalar zayıf; landmark'ları yana dağıt.
- **Parlak zemin ve ghost:** medyan arka planda hareketsiz kalmış kişi hayaletleri; landmark seçiminde kaçın.
- **Sekanslar arası farklar:** kamera pozu değişiyor (3.1); landmark'ları sekanslar arasında karıştırma, aktarım H_seq ile yapılmalı. Mobilya sandalye düzeyinde değişiyor.
- **Açık:** (i) E_s01'de önceki 13/14 denemelerinde hangi modelin (düzlemsel H mi, F mi) kullanıldığı progress.md silindiği için doğrulanamadı; başarısızlığın nedeni olarak "düzlemsel olmayan landmark'a homografi uydurma" ve "lens hatası" iki aday hipotez. (ii) Kamera modeli. (iii) Masa yüksekliklerinin eşitliği.
- Araştırma sınırı: çoğu makalenin yalnız özetini/HTML'ini okudum; tablolardaki sayılar fetch özetlerinden. Lisansları depo sayfalarından aldım, LICENSE dosyalarını tek tek okumadım.

## 11. Kaynaklar

**Café veri seti:** [Kim ve ark., ECCV 2024, arXiv 2312.02878](https://arxiv.org/abs/2312.02878) · [HTML v2](https://arxiv.org/html/2312.02878v2) · [proje sayfası](https://dk-kim.github.io/CAFE) · [POSTECH CVLab](https://cvlab.postech.ac.kr/research/CAFE) · [kod](https://github.com/dk-kim/CAFE_codebase) · [issue #8 (kamera parametreleri yok)](https://github.com/dk-kim/CAFE_codebase/issues/8)

**Tek görüntü geometrisi, kaçış noktası, lens:**
[Criminisi, Reid, Zisserman, Single View Metrology (IJCV 2000)](https://www.microsoft.com/en-us/research/publication/single-view-metrology-4/) ·
[Antunes ve ark., CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Antunes_Unsupervised_Vanishing_Point_CVPR_2017_paper.html) ·
[Gravite öncüllü VP, arXiv 2308.10694](https://arxiv.org/abs/2308.10694) ·
[GeoCalib, ECCV 2024](https://arxiv.org/abs/2409.06704) ([kod](https://github.com/cvg/GeoCalib)) ·
[Zhang ve He, Whiteboard Scanning (dikdörtgenden odak/en-boy)](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/Digital-Signal-Processing.pdf) ·
[Hartley 1994, dönen kameradan öz-kalibrasyon](https://link.springer.com/content/pdf/10.1007/3-540-57956-7_52.pdf) ·
[Fitzgibbon 2001](https://www.microsoft.com/en-us/research/?p=150608) ·
[Kukelova ve ark. 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Kukelova_Efficient_Solution_to_ICCV_2015_paper.pdf) ·
[Radyal bozulma çözücüleri gerekli mi?, arXiv 2505.00866](https://arxiv.org/abs/2505.00866) ·
[Gyroflow lens profilleri](https://docs.gyroflow.xyz/app/advanced-usage/lens-profiles)

**Çoklu kamera / SfM:**
[Sinha, Steedly, Szeliski 2010](https://rd.springer.com/chapter/10.1007/978-3-642-35740-4_21) ·
[Hägerlind ve ark., Robust Multi-view Camera Calibration from Dense Matches, arXiv 2512.15608](https://arxiv.org/abs/2512.15608) ·
[WILDTRACK](https://arxiv.org/abs/1707.09299) · [MMPTRACK](https://arxiv.org/abs/2111.15157) · [AI City 2024](https://arxiv.org/abs/2404.09432) · [COLMAP](https://github.com/colmap/colmap)

**İnsan tabanlı kalibrasyon ve çok düzlemli takip:**
[Takahashi ve ark. 2018](https://openaccess.thecvf.com/content_cvpr_2018_workshops/w34/html/Takahashi_Human_Pose_As_CVPR_2018_paper.html) ·
[CasCalib](https://arxiv.org/abs/2405.06845) ([kod](https://github.com/jamestang1998/CasCalib), lisans belirtilmemiş) ·
[Lee ve ark. 2025](https://arxiv.org/abs/2502.12546) · [Choi ve ark.](https://arxiv.org/abs/2412.19089) ·
[Garau ve ark. 2020](https://link.springer.com/article/10.1007/s11554-020-01002-w) ·
[Liu, Collins, Liu 2011](https://www.bmva-archive.org.uk/bmvc/2011/proceedings/paper117/paper117.pdf) ·
[Eshel ve Moses 2008, baş düzlemi homografileri](https://faculty.runi.ac.il/moses/papers/CVPR08-EshelMoses.pdf) ·
[Khan ve Shah 2006](https://www.doi.org/10.1007/11744085_11) · [Khan ve Shah, çoklu sahne düzlemi](https://ieeexplore.ieee.org/document/4497204)

**3B temel modeller ve eşleştiriciler:**
[DUSt3R](https://arxiv.org/abs/2312.14132) · [MASt3R-SfM](https://arxiv.org/abs/2409.19152) · [MASt3R](https://github.com/naver/mast3r) · [VGGT](https://arxiv.org/abs/2503.11651) ·
[VGGT-Ω](https://arxiv.org/abs/2605.15195) ([kod](https://github.com/facebookresearch/vggt-omega)) · [π³/π³X](https://github.com/yyfz/Pi3) · [MapAnything](https://arxiv.org/abs/2509.13414) ·
[Depth Anything 3](https://arxiv.org/abs/2511.10647) · [RoMa](https://github.com/Parskatt/RoMa) · [RoMa v2](https://github.com/Parskatt/RoMaV2) · [LightGlue](https://github.com/cvg/LightGlue) ·
[Extreme-View Geometry](https://arxiv.org/abs/2511.22686) · [When Wider Views Fail](https://arxiv.org/abs/2609.24839) · [Wid3R](https://arxiv.org/abs/2602.05321) · [Fisheye3R](https://arxiv.org/abs/2603.28896) ·
[Kalibrasyonsuz 3B çok kameralı takip (VGGT), arXiv 2607.22731](https://arxiv.org/abs/2607.22731)

**Metrik derinlik ve öncüller:** [MoGe-2](https://arxiv.org/abs/2507.02546) ([kod](https://github.com/microsoft/moge)) · [IKEA masa/sandalye ölçüleri](https://www.ikea.co.id/en/inspirations/ideal-dining-table-height) ·
[Kore yetişkin boyu (ikincil haber)](https://www.allkpop.com/article/2022/03/the-average-height-of-men-and-women-in-korea-increased-by-this-much-since-1979)

## Ek A. Bu araştırmada çalıştırdığım salt-okunur ön deneyler

Hepsi `C:\Users\emrez\AppData\Local\Temp\claude\ae543c4c39312e8d\897e965f-e035-4938-941f-5872fa45591a\scratchpad\` altında (geçici; kalıcı olmasını istiyorsanız `tools/` altına kopyalayın). Proje dosyaları değişmedi.

| Betik | Ne yapıyor | Sonuç |
|---|---|---|
| `f_from_table.py` | cam15 orta masa 4 köşesinden odak ve poz | f = 555 (dikgenlik) / 1069 (eşit norm, 1,4×0,8 varsayımı): kötü koşullu |
| `error_propagation2.py` | Parametre hatası → zemin hatası (sentetik) | Tablo 3.4 |
| `vp_probe.py`, `vp_k_sweep.py`, `vp_k_sweep2.py` | LSD + RANSAC kaçış noktaları; k taraması | Tablo 3.3; dik üçlü en tutarlı k ≈ −0,38…−0,42 |
| `plumb_probe.py` | Çizgi düzlüğü ile k taraması | En iyi k −0,24…−0,36, eğri düz |
| `same_camera_check.py`, `same_camera_check2.py`, `within_seq_stability.py` | Sekans içi/arası kamera kayması | Tablo 3.1 |
| `rotation_k_probe.py`, `rotation_f_probe.py` | Sekanslar arası saf dönme homografisinden k ve f | k ayrımı yok; f(k) kaçış-noktası eğrisine paralel |
| `k_mismatch_cost.py` | Yanlış k'nın homografi tabanlı yöntemlerde bıraktığı kalıntı | −0,26 vs −0,40: medyan 14,8 px, %90 21,1 px, en çok 87 px |
| `undist_k.py` | k = −0,40 ile düzeltilmiş cam13/cam15 önizlemesi | Gözle daha düz çizgiler |

Sınırlar: kaçış noktası betiği otomatik (RANSAC) ve sınıflandırmayı elle doğrulamadım; k taramasında segment uç noktalarını yeniden düzeltmek kirişsel bir yaklaşım; dolayısıyla "k ≈ −0,4" bir *hipotez*, sonuç değil.
