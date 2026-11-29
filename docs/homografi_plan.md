# İki kamerada homografi ve ortak kişi kimliği

## Pilot ve çalıştırma

E_s01 sekansında cam15 referans kameradır. Homografi cam16 zemin piksellerini cam15 zemin piksellerine taşır. Mesafe ve kalibrasyon hatası referans görüntüsünde piksel cinsindendir. Her kamera yerel takibini ve kendi bölgelerini sürdürür. Ortak kimlikler yalnızca o ana kadar işlenen karelerden üretilir.

Proje ortamında, ana dizinden çalıştırın.

```powershell
python src/run_multicam.py --seq E_s01 --cams 15 16 --calibration configs/E_s01_cam15_cam16.json
python -m unittest discover -s tests -v
```

Standart hedef `outputs/multicam/E_s01_cam15_cam16/` altında üç dosya oluşur.

| Dosya | İçerik |
|---|---|
| `paired.mp4` | Aynı sekans karesi solda cam15, sağda cam16. Renkli G etiketi ortak kimliği, küçük yazı kamera ve yerel kimliği gösterir. Eşleşme bekleyen kişi gri çizilir. |
| `tracks.csv` | Her yerel gözlem için kare, kamera, yerel ve global ID, yerel ve ortak masa, karar durumu ve kaynak pikselinde kutu. Boş global ID henüz onaylanmamış eşleşmedir. `pending` bir veya iki ardışık gözlemde adaylık, `confirmed` o yerel kimliğin ortak bir kimliğe bağlandığı anlamına gelir. |
| `run.json` | Kullanılan kalibrasyon, eşikler, cihaz, kare sayısı, üretilen ortak ID sayısı ve çalışmanın durumu. |

İki kaynaktan birinin karesi eksikse izleyen görüntüler birbirine kaydırılmaz. Başarılı yeni çalışma standart hedefe yayımlanır, varsa önceki çıktı saklanır. Tek kameralı girişler ve bölge dosyaları kendi biçimlerinde kullanılabilir.

## Kamera ve masa kalibrasyonu

```powershell
python tools/homography_tool.py --seq E_s01 --cams 15 16 --output configs/E_s01_cam15_cam16.json
```

Araç mevcut dosya varsa noktaları ve masa eşlemelerini yükler. Başka bir pilot için yeni bir çıktı yolu seçin.

1. **1** ile zemin noktası girin. Önce solda, ardından sağda aynı fiziksel temas noktasını tıklayın. Ortak alanın yakınına, uzağına ve yanlarına yayılmış en az altı çift kullanın. Masa ve sandalye ayaklarının zemine temas noktaları kullanılabilir. İki kamera için bir nokta çiftini aynı senkron karede tamamlayın.
2. **2** ile dönüşüm hesabına girmeyen en az iki kontrol çifti ekleyin. **A/D** önceki/sonraki kareye geçer. **Z** önce yarım kalan tıklamayı, yoksa seçili moddaki son çifti geri alır. Sol görüntüdeki kırmızı işaret sağdaki noktanın projeksiyonudur. Çizgi, işaretlediğiniz referans noktasına olan hatayı gösterir.
3. **3** ile soldaki ve sağdaki fiziksel olarak aynı masanın poligonunun içine tıklayın. Ortak masa numarası referans kameranın numarasıdır. Masa tablaları kişi için zemin noktası üretmez.
4. **S** doğrular ve kaydeder. **Q** çıkar. Nokta çiftleriyle birlikte görüntü boyutları, kamera sırası, dönüşüm, kontrol hataları ve her kameradaki zemin noktalarının dışbükey zarfı saklanır. Eşleme dosyası sekansa ve kamera sırasına bağlıdır.
5. Bir katsayı hatasını gizlememek için uyum noktalarının tümü kullanılır. Her uyum ve kontrol noktasında hata referans köşegeninin %1'ini aşarsa kayıt reddedilir. Dışbükey zarf, pilotun kalibre edilmiş alanıdır. Kamera hareket ettiğinde kalibrasyonu yenileyin.

**Pilot işaretleri.** İki görüntü de 1920 × 1080. Buzdolabı ve bitişik dolap kaidesi, ön ve orta oturma grubundaki ayaklar ve arka perde tarafındaki zemin temasları farklı senkron karelerde incelendi. Dosyada yedi uyum ve iki kontrol çifti var. Kontrol hataları **7,8 ve 20,4 px**, kabul sınırı **22,0 px**. İkinci kontrolün sınıra yakın olması özellikle perde tarafında mesafe kararını daha belirsiz kılıyor. Bu rakamlar nokta hizalamasını ölçer.

| cam15 | cam16 | Ortak masa |
|---:|---:|---:|
| 1 | 1 | 1 |
| 2 | 3 | 2 |
| 3 | 2 | 3 |
| 4 | 4 | 4 |
| 5 | 5 | 5 |

## Yalnızca zemin kalibrasyonuyla kimlik kararı

`run_pose_tracking_lstm.py` içindeki pose → takip → LSTM adımı iki kamerada ayrı tracker, duruş ve sahne durumuyla çalışır. YOLO ve OSNet ağırlıkları paylaşılır. OSNet vektörü, tracker'ın döndürdüğü tespit indeksiyle alınır. `global_tracking.py` yalnızca kamera çifti için ortak kimlik durumunu tutar.

- Ayak bileği güveni en az 0,5 olmalı ve nokta kutunun alt %18'i içinde kalmalıdır. Oturan kişide iki diz ve iki bileğin de görünmesi aranır. Böyle bir nokta varsa kişinin kendi kamera zarfında olması gerekir. İki güvenilir zemin noktasında en düşük kosinüs benzerliği 0,75, en büyük mesafe referans kişi kutusunun yüksekliğinin yarısıdır. Benzerlik ile normalize edilmiş yakınlık eşit ağırlıklıdır.
- Zemin desteği eksikse yalnızca aynı ortak masada görülen iki yerel kimlik aday olabilir. Ayağı görünmeyen kişide kutunun kalibre edilmiş alanla kesişmesi aranır. Bu, kişinin alan içinde olduğuna yaklaşık kanıttır. Bu yolda görünüş benzerliği en az 0,85 olmalıdır.
- Bir aday her iki yönde de en iyi aday olmalıdır. Rakip varsa puan farkı en az 0,05 olmalıdır. Atama bire birdir. Aynı çift üç ardışık karede doğrulanınca G etiketi görünür. Arada kaybolan bir adayın sayacı yeniden başlar. Geçmiş CSV satırları geriye dönük değiştirilmez.
- Bir kez doğrulanmış yerel iz, anlık görünüş değişiminde ortak ID'yi korur. Diğer kameradaki iz sürerken yeni bir yerel kimlik üç gözlemde doğrulanırsa aynı G etiketini devralabilir. Yerel Relinker birleşmesi ve zaman aşımı ortak kimlik tablosuna da uygulanır. Aynı G, bir karede bir kameranın iki kişisine verilemez.
- Kalıcı bağlantı yerel tracker'a dayanır. Tracker aynı yerel ID'yi başka bir kişiye taşırsa global etiket de geçici olarak yanlış kişide görünebilir. Özellikle örtülmelerde yerel ve global etiketler birlikte okunmalıdır.

## İlk pilot sonucu (yalnızca zemin kalibrasyonu)

Gerçek YOLO, OSNet ve LSTM ağırlıklarıyla RTX 4050 üzerinde iki kameranın **315 senkron karesi** işlendi. Çıktıda **6.176 yerel kişi gözlemi ve dört ortak kimlik** var. 1.329 gözlem onaylı bir G etiketi taşıdı, 27 gözlem aday durumda kaldı. Bunlar kişi-kamera satırlarıdır. Video yeniden açılarak 315 kare sayıldı. Bütün CSV üzerinde aynı kamerada ve karede yinelenen global ID bulunmadı.

Aşağıdaki kontrol, görüntüde iki kamerada da seçilen ve iki tarafta yerel takibi bulunan kişilerin elle karşılaştırılmasıdır. Payda her satırda bir kamera çifti ve bir kare içindir. Veri seti kameralar arası kişi kimliği etiketi sunmuyor.

| Kontrol karesi | Karşılaştırılan gerçek çift | Doğru ortak ID | Yanlış birleşme | Kaçırılan eşleşme |
|---:|---:|---:|---:|---:|
| 30 | 10 | 0 | 0 | 10 |
| 180 | 9 | 4 | 0 | 5 |
| 300 | 9 | 3 | 0 | 6 |
| **Toplam** | **28** | **7** | **0** | **21** |

- **Örtülme ve yerel ID değişimi.** cam15 yerel 8, G2 etiketiyle devam etti. cam16 tarafında aynı kişide 140. karede yerel 13 ile, 160. karede yerel 4 ile G2 görüldü. Aradaki karelerde iki kamera kesintisiz ortak etiket üretmedi.
- **Kişilerin birbirinin önünden geçmesi.** 142–157 aralığında mavi tişörtlü kişi koyu tişörtlü kişinin önünden geçti. Öncesi ve sonrasında kalıcı global kimlik takası gözlenmedi. 150–151 civarında örtüşen kutuların kişiye aidiyeti tek görüntüde güvenle ayrılamıyor. Tüm sekans için kimlik değişimi sayısı ölçülmedi.
- **Aynı masadaki kişiler.** Ön masadaki üç kişi incelenen karelerde ayrı kaldı, fakat ortak kimlik alamadı. İlk onay 116. karede geldi. Pilotun belirgin sınırlaması oturan kişilerde düşük eşleşme kapsamıdır. Üç kontrol karesinde yanlış birleşme görülmemesi tüm sekans için doğruluk garantisi vermez.

Mevcut sekiz çalışma zamanı testi ile kamera çiftine eklenen beş test geçti. Yeni testler dönüşüm yönünü ve kontrol noktalarını, eksik senkron kareyi, üç karelik onayı, birbirini geçen adayları, yerel kimlik devrini, aynı masadaki belirsizliği ve ortak alan sınırını kapsar. Eğitim ve MOT değerlendirme kodunda değişiklik yapılmadı.


## Oturan kişiler için üst gövde eşleştirmesi

`src/run_multicam.py`, zemin kalibrasyonunun yanında `<ad>_epipolar.json` dosyasını arar. Pilotun iki kalibrasyonu da `configs/` altındadır. Başka bir üst gövde kalibrasyonu seçmek için `--epipolar DOSYA` kullanılır. Ek dosya yoksa yalnızca zemin kalibrasyonuyla çalışan akış kullanılır. Kamera sırası, sekans, görüntü boyutu veya kontrol noktaları uyuşmazsa çalışma başlamadan hata verilir.

Kalibrasyonu aynı kamera çifti için düzenleme komutu:

```powershell
python tools/homography_tool.py --mode epipolar --seq E_s01 --cams 15 16 --output configs/E_s01_cam15_cam16_epipolar.json
```

**Nokta seçimi.** Her çiftte iki görüntüdeki aynı fiziksel ayrıntıyı işaretleyin. 1 tuşuyla farklı yükseklik ve derinliklerde en az sekiz uyum çifti, 2 tuşuyla hesaba katılmayacak en az iki kontrol çifti girin. Örneğin buzdolabı kulpu, pencere köşesi ve bir masa üzerindeki sabit ayrıntı birlikte kullanılabilir. Oturma alanının ön ve arka kısımlarına ayrı kontrol noktaları koyun. Sağ görüntüdeki çizgi, soldaki noktanın diğer kamerada bulunabileceği konumları gösterir. S ile kaydedin.

**Kalibrasyonun uygulanması.** `src/epipolar.py` iki yönlü nokta-çizgi hatasını kaynak çözünürlükte hesaplar. Aynı düzlemde toplanan noktalar, yetersiz uyum veya bağımsız kontrol noktalarında yüksek hata kalibrasyonun reddedilmesine yol açar. `run.json` çalışma sırasında kullanılan kalibrasyon dosyasını ve dönüşüm matrislerini içerir.

**Masa üstü noktaları ve omuz düzlemi.** Epipolar çizgi aynı masadaki birden fazla koltuktan geçebilir. Bu belirsizliği azaltmak için araçta **3** tuşuyla iki görüntüde aynı masa üstü köşeleri işaretlenir (en az dört, aynı doğru üzerinde olmayan çift). Bu çiftler `tabletop` alanına yazılır ve cam15'ten cam16'ya bir masa düzlemi homografisi verir. `load_seated_matrix` zemin ve masa düzlemlerinin ölçeğini hizalar, sonra oturan kişinin omuz düzlemi için yaklaşık bir dönüşüm türetir (`ground + 1,8 × (masa − zemin)`). Oturan kişinin cam15'teki omuz ortası bu dönüşümle cam16'ya taşınır ve adayın omzuna uzaklığı kutu yüksekliğine oranlanır. `tabletop` alanı yoksa yalnızca epipolar hata ve görünüş benzerliği kullanılır.

- Masa çiftlerinin hatası yalnızca kullanılan yönde, cam16 görüntüsünde ölçülür; sınır 12 px'tir. Ters yön kontrol edilmez, çünkü cam16 masaları daha uzaktan gördüğünden tıklama hatası cam15'e geri taşınırken 1,7–2,4 kat büyür.
- Paralel iki düzlemin göreli dönüşümünde iki özdeğer eşit olmalıdır. Tıklama gürültüsü bu çifti birbirine yakın karmaşık eşlenik bir çifte ayırabilir. Sanal kısım gerçek kısmın %10'unu geçmiyorsa gerçek kısım ölçek olarak kullanılır.
- 1,8 çarpanı omuzların masa yüksekliğinin yaklaşık 1,8 katında olduğu varsayımına dayanır ve ölçülmemiştir. Düzlem farkı fiziksel olarak yüksekliğe değil kameraya olan uzaklığın tersine göre doğrusal değiştiği için doğru çarpan kamera yüksekliğine bağlıdır.

Oturan kişi yolundaki eşikler `src/global_tracking.py` içindeki `SETTINGS` sözlüğündedir:

| Ayar | Değer | Anlamı |
|---|---:|---|
| `seated_similarity` | 0,43 | Oturan kişi yolunda en düşük OSNet benzerliği |
| `upper_body_confidence` | 0,55 | Burun, göz, kulak ve omuz noktalarının en düşük güveni |
| `upper_body_min_matches` | 2 | İki görüntüde de güvenilir en az nokta sayısı; en az biri omuz olmalı |
| `upper_body_median_error` / `upper_body_max_error` | 0,055 / 0,10 | Omuz düzlemi yokken epipolar hata sınırları (kutu yüksekliğine oran) |
| `seated_plane_median_epipolar_error` / `seated_plane_max_epipolar_error` | 0,09 / 0,16 | Omuz düzlemi varken epipolar hata sınırları |
| `seated_plane_shoulder_confidence` | 0,5 | Omuz düzlemi karşılaştırması için en düşük omuz güveni |
| `seated_plane_max_error` | 0,35 | Taşınan omuz ile aday omuz arasındaki en büyük uzaklık (kutu yüksekliğine oran) |
| `seated_plane_weight` / `seated_plane_appearance_weight` | 0,6 / 0,18 | Puan ağırlıkları; kalan 0,22 epipolar puandır |

## Üst gövde ve omuz düzlemiyle pilot sonucu

Pilot kalibrasyonu: `configs/E_s01_cam15_cam16_epipolar.json` içinde 24 uyum, 6 kontrol ve 6 masa üstü çifti var. Epipolar kontrol hataları en fazla **4,7 px**. Masa çiftlerinin cam16'daki hataları **0,6–6,8 px**, sınır **12 px**. Ölçek hizalamasında eşlenik özdeğer çiftinin sanal/gerçek oranı **0,089**.

Aynı 315 senkron kare, aynı ağırlıklar ve RTX 4050 ile yeniden işlendi. Önceki zemin-only çıktısı `outputs/multicam/E_s01_cam15_cam16_previous_3667_clk/` altında saklanıyor.

| | Yalnızca zemin | Zemin + üst gövde + omuz düzlemi |
|---|---:|---:|
| Yerel kişi gözlemi | 6.176 | 6.176 |
| Ortak kimlik | 4 | 11 |
| Onaylı G etiketi taşıyan gözlem | 1.329 | 5.579 |
| Aday durumda kalan gözlem | 27 | 59 |
| Ön masadaki üç kişinin ilk onayı | 116. kare | 3. kare |
| Aynı kamera ve karede yinelenen global ID | 0 | 0 |

İlk başarı ölçütü ön masadaki üç müşterinin, ayağa kalkmalarını beklemeden üç ayrı ve doğru ortak ID almasıydı. Bu ölçüt sağlandı: cam15 yerel 4 ↔ cam16 yerel 9 (G2), cam15 yerel 6 ↔ cam16 yerel 7 (G4), cam15 yerel 9 ↔ cam16 yerel 6 (G6). Üç eşleşme de 3. kareden sekans sonuna kadar değişmedi.

Doğruluk elle kontrol edildi. 100., 180. ve 250. karelerde her ortak ID'nin iki kameradaki kırpıntıları kaynak çözünürlükte yan yana karşılaştırıldı. Veri seti kameralar arası kimlik etiketi sunmadığı için bu kontrol sayısal bir metrik değildir.

- G2 siyah üstlü kadın, G4 lacivert tişörtlü kişi, G6 beyaz baskılı tişörtlü kişi (ön masa). G3 mavi tişörtlü kişi, G7 kırmızı tişörtlü kadın, G10 ekose gömlekli kadın. İncelenen karelerde yanlış birleşme görülmedi.
- **Kimlik bölünmesi.** G1 ve G11 aynı kişidir (siyah ceketli, maskeli). G1 140. karede bitiyor, G11 276. karede başlıyor. Yerel takip koptuğu için kişi yeni bir ortak ID aldı. Bu yanlış birleşme değil, kaçırılmış bir süreklilik.
- Üç kontrol karesi tüm sekans için doğruluk garantisi vermez. 1,8 çarpanı ve özdeğer eşiği tek pilot verisiyle seçildi. Başka kamera çiftlerinde ayrıca doğrulanmalı.

Testler: 8 çalışma zamanı, 7 kamera çifti ve 9 epipolar kalibrasyon testi, toplam 24 test geçti. Epipolar testlerinden biri pilotun gerçek kalibrasyon dosyalarını yükler. Bu test, doğrulama kuralı değiştiğinde kayıtlı dosyanın artık yüklenmediğini yakalamak için eklendi.

## Dört kamera durumu (29 Kasım 2026)

Kod dört kamerayı destekliyor, ama cam13 ve cam14 için kalibrasyon yapılamadı. Ortak kimlik şu an yalnız cam15–cam16
çiftinde çalışıyor.

**Hazır olanlar**
- `src/rig.py`: Her kameranın zeminini referans kameraya bağlayan yapılandırma (`--rig`). Zincirleme bağlantıyı ve
  epipolar dosyalarını yükler. İki kameralı pilot, içeride tek çiftli bir rig olarak çalışır.
- `src/global_tracking.py` → `MultiCamTracker`: 2–4 kamerada kimlik ataması. Dolaylı bağlantı ve "bir kamerada bir G"
  kuralı var. İki ayrı G, 6 ardışık karede doğrulanırsa ve hiçbir kamerada aynı anda iki kişi oluşmuyorsa birleşir.
- `src/run_multicam.py`: `--cams` 2–4 kamera alır. 4 kamerada 2×2 `grid.mp4` üretir. İki kameralı komutun çıktısı
  önceki sürümle birebir aynıdır (6.176 satır, global ID farkı 0).
- `src/lens.py` ve `configs/lens.json`: Tek parametreli lens bozulması modeli; dört kamera için ortak k = -0,26.
  Henüz pipeline'a bağlı değil, yalnız kalibrasyon aracında kullanılıyor.
- `tools/calib_assist.py`: Arka plan görüntüsü, SIFT adayları, nokta kırpıntıları, zemin ızgarası ve lens tahmini.

**Neden durdu**
- cam13 ve cam14 odaya karşı uçtan bakıyor. cam15 ile ortak alan görüntü kenarlarına düşüyor ve sık sık kapanıyor.
- SIFT eşleşmesi yalnız cam15–cam16'da çalıştı.
- Kişilerin iskelet noktalarından toplanan karşılıklar az, gürültülü ve sahneye iyi yayılmamış.
- Görüntülerden elle seçilen sabit işaretlerle kurulan geometri iç tutarlılık testlerini geçmedi:
  - Birini dışarıda bırakma kontrolünde hata 10–206 px.
  - Paralel düzlem sağlamasında hata 35–530 px.
- İki kamerada da görünen sabit zemin noktası neredeyse yok.

Ayrıntılar `.superpowers/sdd/2026-11-29-dort-kamera-ortak-kimlik/progress.md` içindeki kayıttadır. Kalibrasyon
için oda planına işlenmiş birkaç metre ölçüsü ya da kafede alınmış kalibrasyon görüntüleri en doğrudan çözümdür.

## Görünüşle ortak kimlik (dört kamera, çevrimdışı)

`python src/run_global_ids.py --seq E_s01 --cams 13 14 15 16` her kamerada tek kamera takibini çalıştırır. Her iz
için örtülmemiş, kenara değmeyen ve yeterince büyük kırpıntıların OSNet vektörlerinin ortalamasını alır. İzleri
`src/global_ids.py` ile kümeler. Algoritma regob/vehicle_mtmc (MIT) `mtmc_clustering` uyarlamasıdır: average linkage,
en benzer çift önce.

Kısıtlar:
- Aynı kamerada zamanda örtüşen iki iz aynı kişi olamaz.
- Farklı kameralardaki kümeler en az 3 kare birlikte görülmüş olmalıdır.
- cam15–cam16 geometrik eşleşmeleri zorunlu bağdır.

Çıktı `outputs/global_ids/E_s01/` altındadır: `grid.mp4`, `tracks.csv`, `clusters.csv`, `run.json`. Ölçüm
`python tools/eval_global_ids.py` ile yapılır. Etiketler `tests/data/e_s01_identities.json` dosyasındadır: 7 kişi,
19 görünüm.

| min_sim | Küme | Etiketlerde yanlış birleşme | Doğru kamera çifti bağı | Bölünme |
|---:|---:|---:|---:|---:|
| 0,40–0,50 | 14 | 0 | 12 | 3 |
| 0,60 | 19 | 0 | 10 | 5 |
| 0,65 (varsayılan) | 24 | 0 | 10 | 5 |

Etiket ölçümü yalnız etiketli kişiler arasındaki birleşmeleri sayar. Kümelerin kırpıntılarla görsel kontrolü, etiket
dışında kalan hatalar da gösterdi:
- 0,40–0,50'de kırmızı üstlü kadın beyaz üstlü bir kadınla, cam14'teki lacivert gömlekli adam siyah tişörtlü biriyle,
  ekose kadın cam13'teki mavi tişörtlü biriyle birleşti.
- 0,65'te bu birleşmelerin bir kısmı ayrıldı. Lacivert/siyah ve ekose/cam13 birleşmeleri sürüyor.

Ayırt edici giysili kişiler dört kamerada doğru bağlandı: Patagonia, selfie, Stussy, kırmızı, siyah ceketli adam
(0,5'te) ve ekose. Koyu ve benzer giyinenler ile cam13'ün eğik ve kapanmalı görüşü ise karışıyor. Aynı kişi ve farklı
kişi benzerlikleri örtüşüyor (yaklaşık 0,4–0,7), bu yüzden yalnız görünüşle herkese hatasız ortak kimlik verilemiyor.

### BoxMOT ReID karşılaştırması

`python tools/compare_reid.py`, önbellekteki izler için BoxMOT ReID modelleriyle vektör çıkarır ve etiketli
kişilerde aynı kişi / farklı kişi ayrımını AUC ile ölçer. Etiketli kişilerde 14–15 aynı kişi ve 80–92 farklı kişi
çifti var; sayılar gürültülü olabilir.

| Model | AUC | Karşılıklı kameralarda AUC |
|---|---:|---:|
| osnet_x1_0 + Café ince ayarı (proje) | 0,821 | 0,756 |
| osnet_x1_0_msmt17 | 0,893 | 0,866 |
| osnet_ain_x1_0_msmt17 | 0,912 | 0,903 |
| **osnet_ibn_x1_0_msmt17** | **0,940** | **0,940** |
| lmbn_n_market | 0,855 | 0,810 |

Önerilen akış:

```
python src/run_global_ids.py --seq E_s01 --cams 13 14 15 16
python tools/compare_reid.py --models osnet_ibn_x1_0_msmt17.pt
python src/run_global_ids.py --reuse --features outputs/global_ids/features_osnet_ibn_x1_0_msmt17.npz
```

IBN vektörleri ve `min_sim=0.60` ile etiketli kişilerde sonuç: yanlış birleşme 0, doğru bağlanan kamera çifti 15,
bölünme 0. Café OSNet ile en iyi sonuç 12 doğru bağ ve 3 bölünmeydi. 55 iz 17 kümede toplandı, 14 küme birden çok
kamerada.

Görsel kontrolde etiket dışında kalan sorunlar:
- cam13'teki mavi gömlekli bir iz ekose kadının kümesine katılmış görünüyor.
- cam14'teki siyah ceketli adam diğer kameralardaki kümesinden ayrı kalmış.
- Masaya başını koyan kişinin cam15/16 izleri cam14'teki başka bir izle birleşmiş olabilir.

İki hata düzeltildi:
- cam15–16 geometrik eşleştiricisi aynı G'yi bir kamerada örtüşen iki ize verebiliyordu. Zorunlu bağlar artık bu
  durumda birleştirilmiyor.
- Relinker'ın sonradan birleştirdiği iki kimlik aynı karede göründüğünde G yalnız asıl kimliğe veriliyor.

Sonuçta CSV'de aynı kare ve kamerada yinelenen G yok.

### Ortak masa kısıtı ve boyut eşiği

- `configs/E_s01_tables.json`: Her kameranın masa numarası ortak masa numarasına eşlendi. Ortak numara olarak cam15
  numaraları kullanılır. Eşleme görüntülerden elle yapıldı; metre ölçümü gerekmez.
- Farklı kameralardaki iki iz, birlikte görüldükleri karelerin en az 5'inde farklı ortak masalarda oturuyorsa (ve bu,
  aynı masada görüldükleri kareden fazlaysa) aynı kişi sayılmaz (`--table-conflict`).
- Ortanca kutu yüksekliği 150 px'in altındaki izler G almaz ve yerel kimlikle kalır (`--min-height`).

Sonuç (IBN vektörleri, `min_sim=0.60`): 54 iz, 17 küme (15'i birden çok kamerada). Etiketli kişilerde yanlış
birleşme 0, doğru bağlanan kamera çifti 15, bölünme 0. Yinelenen G yok.

Siyah ceketli maskeli adam artık cam13, cam15 ve cam16'da tek G altında. Görsel kontrolde iki şüpheli küme kaldı;
ikisinde de ilgili izler masaya atanmadığı için masa kısıtı onları yakalayamıyor:
- cam13'teki mavi gömlekli bir iz ekose kadının kümesinde.
- cam14'teki siyah ceketli iz iki kadınla aynı kümede.

### İstenen kısıtların değerlendirmesi ve eklenenler

| İstek | Sonuç |
|---|---|
| Aynı kamera ve karede iki kişiye aynı G verilmesin | Zaten vardı: aynı kamerada zamanda örtüşen izler birleşmez, Relinker takma ad çakışması `frame_ids` ile çözülür. Yinelenen G 0. |
| Hız sınırı | Kamera içi eklendi: aynı kameranın iki parçası, kişi aradaki boşlukta o mesafeyi yürüyebiliyorsa birleşir. Sınır (0,5 + 4 × boşluk sn) kutu boyu, Relinker formülü (`--speed`). Kameralar arası hız sınırı için metre cinsinden ortak zemin gerekir; şu an yok. |
| 3–10 sn'lik kayan pencere | Gerekmedi: çevrimdışı kümeleme bütün videoya ileri ve geri bakıyor. Kayan pencere yalnız canlı akış için gerekir. |
| En net N kırpıntıdan galeri | Eklendi: iz başına puanı en yüksek 10 kırpıntı tutulur (kutu yüksekliği × Laplacian varyansı). İz benzerliği galeriler arası en iyi 3 çiftin ortalamasıdır (`--similarity gallery`, varsayılan). "Dar açılı kamera" bu kurulumda yok; dört kamera aynı geniş açılı model, yakınlık kutu boyuyla puana giriyor. |
| Oturan kişide ayak noktası tuzağı | Zaten çözülüydü: zemin noktası yalnız cam15–16 eşleşmesinde kullanılıyor. Oturan kişide diz ve bilekler görünmüyorsa nokta üretilmiyor; omuz düzlemi ve ortak masa devreye giriyor. |

IBN modelinde etiket AUC'u: ortalama vektörle 0,928, galeriyle **0,962** (karşılıklı kameralarda 0,927 → 0,964).

Sonuç (galeri, `min_sim=0.60`): 54 iz, 20 küme. Etiketli kişilerde yanlış birleşme 0, doğru bağ 14, bölünme 1
(kırmızı üstlü kadının cam14 izi ayrı kaldı). Yinelenen G 0. Önceki iki şüpheli küme düzeldi:
- cam14'teki siyah ceketli adam artık diğer üç kameradaki kümesinde.
- cam13'teki mavi gömlekli iz ekose kadının kümesinden ayrıldı.

`min_sim=0.55`'te bölünme kalmıyor, ama cam13 hatası geri geliyor. Yanlış birleşme daha kötü sayıldığı için
varsayılan 0,60.

Önerilen komutlar:

```
python src/run_global_ids.py --seq E_s01 --cams 13 14 15 16
python tools/compare_reid.py --models osnet_ibn_x1_0_msmt17.pt
python src/run_global_ids.py --reuse --features outputs/global_ids/features_osnet_ibn_x1_0_msmt17.npz
```

### Kroki ve kaba konum kuralı

- `configs/E_s01_plan.json` yaklaşık bir krokidir (metre), `tools/build_plan.py` ile üretilir.
  - Ölçek: cam15'te orta masanın üst yüzeyi 1,4 × 0,8 m kabul edildi.
  - cam13, cam14 ve cam16, görsel olarak doğrulanmış kümelerdeki kişilerin aynı karedeki ayak noktalarıyla
    (lens düzeltmesinden sonra, RANSAC) cam15'e, oradan krokiye bağlandı.
  - Kontrol noktası hataları 0,05–0,19 m. Bu yalnız iç tutarlılıktır; ölçek masa üstünden geldiği için %30'a kadar
    yanlış olabilir.
- Doğrulama: Aynı yöntem cam16 için pilotun elle seçilmiş zemin noktalarında 9–54 px (cam15'te ~0,3–0,4 m) hata verdi.
- Kuşbakışı mozaik (`python tools/calib_assist.py plan` → `outputs/calibration/plan_mosaic.png`) zemin doğruluğunu
  ölçmeye uygun değil: masa üstleri zeminden yüksekte olduğu için karşılıklı kameralarda ters yönlere kayıyor.
- **Kural:** Farklı kameralardaki iki iz, masada oturmadıkları en az 5 ortak karede krokide ortanca 1,5 m'den uzaksa
  birleşmez (`--max-dist`). Kalibrasyon kümelerden üretildiği için kural yalnız eleme yapar, birleştirmez.
- **Sonuç:** Kural 1,5 m'de de 2,5 m'de de hiçbir kümeyi değiştirmedi.
  - Aynı kümedeki kamera çiftleri krokide 0,1–0,6 m uzakta (biri 1,36 m).
  - Farklı kümelerdeki çiftlerin ortanca uzaklığı 0,85 m, dörtte biri 0,5 m'den yakın. Kafe kalabalık olduğu için
    kaba konum yan yana duran kişileri ayıramıyor; yalnız odanın farklı uçlarındaki kişilerin birleşmesini önleyen
    bir güvenlik ağı olarak kalıyor.
  - 54 izin 31'inde konum var; diğerleri hep masada oturuyor ve onlar için masa kuralı devrede.

