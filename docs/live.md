# Canlı işleme: durum ve açık sorun

Dashboard'un **Canlı İzleme** sayfası şimdilik kapalı. Dashboard kesitin çevrimdışı sonucunu (Kayıt Analizi) gösteriyor.
Canlı sayfayı açmak için adresin sonuna `?live=1` ekle: `http://localhost:8800/?live=1`.

Bu belge canlı tarafta yapılanları, ölçülenleri ve çözülmemiş kimlik sorununu özetler.

## Ne yapıyor

Kod: `cafe/dashboard/live.py` (oturum), `cafe/dashboard/live_ids.py` (kimlik düzeltmesi), `cafe/dashboard/serve.py`
(HTTP: `/api/live/start|stop|info|state|stream.mjpg`), `cafe/dashboard/static/index.html` (Canlı İzleme sayfası).

Bir kesitin dört kamerası kaynak hızında, kare kare işlenir. Kare başına adımlar `cafe/multicam/run.py`'nin ilk
geçişiyle aynıdır:

1. Pose: dört kamera tek toplu geçişte. ReID: bütün kutular tek geçişte (`ReID.many`). İki aşamalı önden okuma
   (prefetch) ile kare okumaya paralel çalışır.
2. Kamera başına yerel takip (Deep OC-SORT + Relinker) ve duruş (posture LSTM), sahne (masa bölgesi).
3. Kameralar arası çevrimiçi ortak kimlik (`WorldTracker`) ve kanıt toplama (`tracklet_ids.Evidence`, ayrı iş parçacığı).
4. Karar iş parçacığı: her `UPDATE_EVERY` (10) karede bir son `WINDOW_SEC` (30 sn) üzerinde masa / sıra kararları
   (`table_stats` kuralları) ve GroupNet grup aktivitesi.
5. Yayın iş parçacığı: kare `LAG_SEC` (10 sn) sonra, kararlar o kadar ileriyi görmüşken çizilir; MJPEG akışı ve durum
   (masalar kırmızı / yeşil, masada ve kuyrukta olanlar, kuyruk süresi, boşalan masa uyarısı, kat planı) tarayıcıya gider.
6. Kesit bitince aynı çalıştırmanın topladıklarından kesin sonuç üretilir (`run.finalize` → `run.complete` →
   aktivite → dashboard verisi); kareler yeniden işlenmez.

Hız (RTX 3060 Laptop, dört kamera): ~4,8 kare/sn işleme; kaynak 5 kare/sn.

## Hız için yapılanlar

İlk sürüm ~2 kare/sn işliyordu ve 10. saniyeden sonra yayın donuyordu. Sebep: kameralar arası ReID kamera başına
150 ms, kararlar ana döngüde 175 ms.

- Karar ve yayın ayrı iş parçacıklarına alındı.
- Pose ve ReID iki aşamalı önden okuma.
- Aktivite özelliklerinin bağlamı kısaltıldı.
- `table_stats` oy hesabı vektörleştirildi.
- `UPDATE_EVERY` 5'ten 10'a çıkarıldı.
- fp16 pose denendi, kazanç olmadı, geri alındı.

## Açık sorun: canlıda kimlik değişimi

Canlı videoda kişilerin numarası anlık değişip geri dönüyor (ör. G1 → G40 → G1). Çevrimdışı sonuç videolarında bu
görünmüyor.

### Sebep (E_s02 ve A_s01 üzerinde ölçüldü)

- **Optimizasyon değil.** E_s02 çevrimiçi kipte toplu pose / ReID açık ve kapalı çalıştırıldı: kutular ve numaralar
  birebir aynı (kutu farkı ortalama 0,01 px). Toplu çalıştırma yalnız hızı ikiye katlıyor (159 sn → 78 sn).
- **Canlı motor değil.** `run.py --online` ile aynı numaralar çıkıyor.
- **Asıl sebep kamera takipçisi ve çevrimiçi kimliğin yapısı.** Örtüşen kişilerde (biri masadakinin önünde durunca)
  Deep OC-SORT kişiye kare kare farklı yerel iz veriyor. Örtülen kişinin kutusu küçülünce yeni iz açılıyor, eski iz
  birkaç kare sonra geri dönüyor; bazen de iz yandaki kişiye kayıyor. Çevrimiçi kimlik bu izleri olduğu gibi taşıyor.
  Yeni iz doğduğunda eski iz hâlâ yaşadığı için aynı kamerada aynı numarayı alamıyor ve yeni numara açılıyor.
- E_s02 görünen değişimler: 16'sı yeni doğan iz, **73'ü var olan iki iz arasında gidip gelme**, 21'i aynı izde
  numara değişimi. Çevrimiçi 34 numara, çevrimdışı 18 kişi; 9 çevrimiçi numara iki kişiyi karıştırıyor.
- **Çevrimdışı nasıl gizliyor:** kesit bitince `tracklet_ids.assign` her yerel izi düğüm alıp bütün kesitin
  kanıtıyla kümeliyor. Hiç birlikte görülmeyen, 3B konumu ve görünüşü aynı kişiyle tutan izler tek kişi oluyor;
  kayan iz bölünüyor. Bunun için kare çizilirken o anın sonrasını da görmek gerekiyor; canlıda bu yok.
- Yan bulgu: dataset kesitleri ~7 sn'lik kliplerin art arda eklenmiş hâli. Her klip geçişinde görüntü ~1 sn geri
  sarıyor (kaynak veride). Değişimler bu anlara yoğunlaşmıyor, asıl sebep bu değil.

### Denenenler

| Deneme | Sonuç |
|---|---|
| Yayın gecikmesi 3 sn | Görünen değişim 26 (10 sn'de 23, sonsuz gecikmede 13) |
| Örtülen ikinci kutuyu atma | Zararlı: atılan kutuların hepsi başka gerçek kişilerdi |
| Yeni izi başka kamerada aynı noktadaki kişiye bağlama | 34 → 25–29 numara, bağlamaların ~yarısı yanlış |
| Yeni izi aynı kamerada kaybolmuş ize bağlama ("yaşayan iz") | Neredeyse etkisiz (110 → 107), bağlamaların yarısından fazlası yanlış |
| **Pencereli kimlik düzeltmesi (şu an açık)** | Aşağıda |

### Şu anki çözüm: pencereli kimlik düzeltmesi (`live_ids.py`)

- Ayrı süreçte (spawn) her `TURN_SEC` (10 sn) bir, son `WINDOW_SEC` (90 sn) üzerinde çevrimdışı kimlik adımı
  (`run.resolve_ids`) çalışır. Ana süreç her karenin gözlem ve kayıtlarını kuyrukla gönderir.
- `IdView` turların sonucunu ekrandaki numaralara çevirir. Yeni turun kümeleri, ekranda gösterilmiş numaralarla en çok
  örtüştüğü numarayı alır. Tura girmemiş kayıt sırayla şunu alır: yerel izin son numarası, çevrimiçi kimliğin bağlı
  olduğu numara, ya da yeni numara. Gri kutu yok.
- Ölçüm (pencerenin son 10 sn'si, yani ekrana çıkacak kısım): E_s02 89 → 34, A_s01 23 → 6 görünen değişim. 60 sn'lik
  pencere daha zayıf (89 → 57), 30 sn'lik neredeyse etkisiz.
- Maliyet: 90 sn'lik pencerede bir tur 3–9 sn CPU; sürekli bir çekirdeğin ~%30–85'i. GPU kullanmaz.
- **Kalan sorun (kullanıcı testi):** anlık değişimler hâlâ var. Sebebi büyük olasılıkla şu: tur 10 sn'de bir başlayıp
  3–9 sn sürdüğü için 10 sn gecikmeyle çizilen karelerin bir kısmı henüz hiçbir tura girmemiş oluyor ve yedek kurala
  düşüyor. Bu ölçülmedi.

### Önerilen yönler (denenmedi)

1. **Yayın, kareyi kapsayan tur bitene kadar beklesin.** Her kare düzeltilmiş çıkar, ama gecikme ~15–20 sn olur.
   Kullanıcı bu kadar gecikmeyi istemedi (hedef ~5 sn).
2. **5 sn gecikmeyle kısa ömürlü numarayı süzmek.** Bir kamerada numara G1 → G40 dönüp G1 birkaç saniye içinde aynı
   yerde geri geliyorsa aradaki kareler G1 çizilir. Ayrı süreç gerekmez. Önce mevcut çevrimiçi çıktılarda simüle
   edilip yanlış tutma oranı ölçülmeli.
3. **Kaynakta çözüm:** Deep OC-SORT'un örtüşmede iz gidip gelmesini düzeltmek. Hem canlıyı hem çevrimdışını
   etkiler, en temiz ama en uzun iş.

### Ölçümü tekrarlamak

`run.py`'yi çevrimiçi kimlikle çalıştırmak, canlının ekranda göstereceği numaraları verir:

```
python -m cafe.multicam.run --seq E_s02 --cams 17 18 19 20 --online --tag online
```

Çıktının `tracks.csv`'si aynı kesitin çevrimdışı (`_demo`) `tracks.csv`'siyle satır satır aynı kutuları içerir
(frame, camera, local_id); `global_id` sütunları karşılaştırılarak görünen değişim sayılabilir.
