# Çok kameralı takip: ortak kimlik

Kod: `cafe/multicam/`. Çalıştırma ve çıktılar için bkz. [README](../README.md).

## Canlı kimlik (`world_tracking.py`, `--online`)

Kişiler zemin planında metre cinsinden izlenir. Bir gözlem, başka kamerada görülen bir izle eklem noktalarının
üçgenlemesi tutarlıysa (oturanlar için aynı masa) ya da tek kameradan kestirilen konumu ve görünüşü uyuyorsa o ize
bağlanır. Görüşlerinin çoğu tutarlı olan iki iz birleşir; bir yerel ID başka birine geçtiğinde (sıçrama, kalkış, uzun
süreli çelişki) bağ koparılır; sıradan çıkan kişilerin kimlikleri sıraya girmeden önceki görünüşlerine göre düzeltilir.

## Çevrimdışı kimlik (varsayılan; `tracklet_ids.py`, `pair_llr.py`)

Ortak kimlikler kesit bitince bütün kesitin kanıtıyla yerel iz düzeyinde yeniden belirlenir:

- **Kenar ağırlıkları.** Farklı kameralardaki her iki yerel iz için kesit boyunca 3B uyum ve çelişki (örtülmüş
  kutularınki zayıflatılarak; görüntü kenarından kesilen kutuya dayanan 3B çelişki sayılmaz, çünkü iskelet eksiktir ve
  kenarda lens hatası büyüktür) ile temiz karelerin ReID benzerliği aynı kişi olma log-oranına çevrilir. Bu çeviri
  **etiketsizdir**: her kesit, GT görmeden kendi verisinden öğrenir. Kesin aynı çiftler (güçlü 3B eşleşmeler ve onların
  geçişli eşleri) ile kesin farklı çiftler (bir kişinin eşiyle aynı kamerada birlikte görülenler) başlangıç etiketidir;
  geometri ve görünüş için artan log-oran eğrileri bütün çiftler üzerinde EM ile yeniden kestirilir; temiz görünüşü
  olmayan çiftte görünüş 0 katkı verir.
- **Kesin ayrılık (cannot-link).** Aynı kamerada 2 kareden fazla (`MAX_OVERLAP = 2`) birlikte görülen izler ve en az 5
  eş-görünür karede medyan üçgenleme hatası kutu boyunun 0,25'inden büyük olan iki kameradaki izler.
- **Zamansal kenar.** Aynı kamerada biri bittikten sonra 10 sn içinde yakında başlayan iki iz arasına (yerel takipçi
  kişiyi kaybedip yeni izle sürdürdüğünde) konum ve görünüşe göre olumlu bir kenar eklenir.
- **Sahne kesmesi.** Bütün kameralarda görüntü aynı anda tamamen değişirse (birleştirilmiş ya da atlayan kayıt) bütün
  yerel izler o karede bölünür; kesmenin iki yanındaki kimlikler birbirine bağlanmaz (`run.json` → `scene_cuts`).
- **İz bölme.** Bir yerel izin görünüşü son karelerinin ortalamasından birden uzaklaşırsa ve değişim kalıcıysa
  (önden geçen birinin kısa süre örtmesi sayılmaz) iz o karede bölünür. Ardışık parçalar arasında zayıf bir "aynı kişi"
  kenarı kalır; başka kameralardaki kanıt aksini göstermezse parçalar yeniden birleşir. Hiçbir şeyle birleşmeyen kısa
  parçalar izin komşu parçasına katılır. İki iz kişileri takas ettiğinde, birindeki açık değişimin yanında öbüründeki
  hafif değişim de bölme sayılır. Bir iz biterken aynı kameradaki başka bir iz onun kişisini devralırsa (görünüşü biten
  izinkine döner) o iz de bölünür.
- **Belirsiz 3B uyum.** Bir karede bir gözlem öbür kamerada birden çok kişiyle 3B uyumluysa (yan yana oturanlar o
  kamera çifti için aynı epipolar düzlemde kalır) bu uyumlar uyduğu kişi sayısının karesine bölünerek zayıf sayılır.
- **Kümeleme.** İzler açgözlü kenar daraltmayla (GAEC) kişilere kümelenir; ardından düğümler komşu kümelere taşınarak
  yerel arama yapılır. Hiç kanıtı olmayan parçalar (çoğunlukla örtülü izler) izlerinin kanıtlı komşu parçasına döner.
  Yalnız kalan kısa izler (birkaç kare) birlikte görüldükleri karelerin kanıtıyla en uyumlu kümeye katılır.
- **Son kontrol.** Bir kamerada bir karede aynı kimlik iki kutuda kalırsa daha kısa izin kutusu o karede başka uygun
  bir kişiye geçer, yoksa kimliksiz kalır (`tracks.csv`'de boş `global_id`, videoda gri kutu).

Kanıt `evidence.npz` + `evidence_meta.json` olarak saklanır (güvenli NumPy + JSON; eski `evidence.pkl` çıktıları
geriye dönük uyumlu okunur): kameralar arası çift sonuçları, gözlem kayıtları (kutu, keypoint, ReID, yakınlık, zemin
konumu), kamera matrisleri ve lens katsayıları. `python -m cafe.tools.replay_ids <çıktı> ...` kimlik adımını bununla
GPU'suz, saniyeler içinde yeniden çalıştırır.

## Kimlik ölçümleri

Kameralar arası kimlik GT'si yalnız D_s01–03'te var (`data/cafe_rt/sequences/D_s0X/xcam_gt.json`). Kimlik adımının
eşikleri D_s01+D_s02'de ayarlandı; D_s03 ayarda kullanılmadı (ayrılmış test). GT'siz kesitler (D_r01–05)
`cafe/multicam/qa.py`'nin etiketsiz metrikleriyle izlenir:

| Metrik | Anlamı |
|---|---|
| `ids` | çıktıdaki toplam benzersiz ortak kimlik sayısı |
| `duplicate_boxes` | aynı kamera ve karede aynı kimliği taşıyan fazla kutu (olanaksız; 0 olmalı) |
| `xcam_contradiction` | aynı kimliğin eş zamanlı iki kamera görüntüsünden 3B çelişenlerin payı |
| `bimodal_ids` | temiz ReID görünüş vektörleri iki ayrı kişiye ayrılan (karışmış) kimlik sayısı |
| `speed_jumps` | kimliğin üçgenlenen zemin konumunda > 4,5 m/s sıçrama (gizli kimlik değişimi) |
| `ghost_links` / `spatial_breaks` | 3 sn / 15 sn içinde aynı yerde biten ve başlayan iki ayrı kimlik (eksik birleştirme) |
| `interior_births` / `interior_deaths` / `flicker_ids` | kesit ortasında doğan / biten, 2 sn'den kısa kimlikler |
| `orphans` | üç kameranın gördüğü bölgede 5 sn'den uzun tek kamerada kalan kimlik |
| `pair_error` | kamera çifti başına aynı kimliğin üçgenleme hatası (kalibrasyon göstergesi) |

Kimlik adımlarının ölçülen etkisi (`cafe.tools.replay_ids`; D_s IDF1 ve kimlik değişimi GT'li, D_r sütunları beş
kesitin toplamı):

| Adım | D_s IDF1 | D_s01 / D_s02 / D_s03 | fazla / karışık kimlik | kimlik değişimi | D_r kimlik | D_r yinelenen kutu | D_r 3B sıçrama |
|---|---|---|---|---|---|---|---|
| Taban (lojistik model, GT ile öğrenilmiş) | 0,964 | 0,952 / 0,963 / 0,977 | 7 / 5 | 60 | 81 | 102 | 5 |
| + etiketsiz LLR (EM ile) | 0,967 | 0,947 / 0,976 / 0,977 | 7 / 6 | 49 | 91 | 91 | 12 |
| + 3B cannot-link, zamansal kenar, yinelenen kutu çözümü (son hâl) | 0,969 | 0,952 / 0,976 / 0,978 | 6 / 5 | 57 | 75 | 0 | 7 |

## Denenip varsayılana alınmayanlar

- **Yakınlık kapılı iz bölme** (ölçülüp elendi, kodda bayrağı yok): 328 görünüş kesmesinin 327'sinde zaten bir komşu
  yakın (kafede insanlar yan yana), kapı hiçbir kesmeyi elemiyor. Asıl sorun ters yönde: 54 gerçek yerel iz takasının
  25'inde kesme yok; görünüş eşiğini gevşetmek (daha çok kesme) IDF1'i değiştirmiyor, kimlik değişimini artırıyor. 3B
  sıçrama kesmesi de zayıf sinyal (takasların yalnız 5 / 44'ünde > 1 m).
- **3B yüksekliğe göre duruş koruması** (ölçülüp elendi, kodda bayrağı yok): geometrisi tutarlı çelişki satırlarının
  15.634'ü farklı, 687'si aynı kişiye ait; korumak zararlı.
- **Hız cannot-link'i** (`VEL_MAX`, varsayılan kapalı; `ClusterConfig` / `replay_ids --set` ile açılabilir): tek görüş
  uç konumları için fazla gürültülü, kimlik değişimi 52 → 60.
- **Kamera-dengeli görünüş normalizasyonu** (`APP_CAM_NORM`) ve **çok prototip** (`APP_PROTOS=2`; varsayılan kapalı):
  görünüşün aynı / farklı kişi ayırma gücü belirgin artıyor (AUC 0,886 → 0,944) ama D_s IDF1 değişmiyor, D_r'de etkisi
  karışık; çok prototip etkisiz.
- **Kamera dönmesi inceltmesi** (`cafe/tools/refine_rotation.py`): kalibrasyon kapısından (medyan < 8 px, p90 < 18 px)
  geçemeyen kamera çifti D_s01–03'te 6 / 18, D_r01–05'te 7 / 30 (hepsi cam13 ya da cam14'lü); kamera başına 0,2–1,7°
  düzeltmeyle ayrılmış karelerde 1 / 18 ve 1 / 30 (en kötü çift D_s03 14-16: medyan 11,6 → 4,8 px). D_s01–03
  inceltilmiş kameralarla yeniden çalıştırıldığında kimlik içi 3B çelişki 0,157 → 0,114 düşüyor, IDF1 değişmiyor
  (0,969), kimlik değişimi 57 → 60. Bu yüzden `cameras_rot.json` ayrı dosya olarak duruyor; `cameras.json` değişmedi.
- **Kesin çözücü** (`SOLVER="exact"` ve LP üst sınırı `SOLVER="bound"`; varsayılan `"gaec"`): cutting-plane MILP bu
  boyutta (≈5.000 kenar) 30 dakikada bitmiyor. LP gevşetmesi üst sınırı GAEC'in D_s03'te kanıtlı optimum, D_s02'de
  %0,07, D_s01'de en çok %1,84 uzakta olduğunu gösteriyor: kalan hatalar çözücüden değil kenar kanıtından.

## Kalan hatalar

Kalan kimlik değişimleri (D_s01–03'te kamera başına 57) çoğunlukla yan yana oturan kişiler arasında yerel takipçinin
yaptığı takaslar (23) ve kişinin yerel izinin bitip yenisinin başka kimlikle başlaması (26); IDF1 kaybının yarısından
fazlası tespit eksiğinden (%2,9 GT kutusu eşlenmiyor).
