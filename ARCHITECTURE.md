# Mimari

Nasıl çalıştırılacağı ve kliplerin yeri için [README.md](README.md).

## 1. Genel yapı: iki servis, bir ortak çekirdek

```mermaid
flowchart LR
    U["Tarayıcı"] <-->|"HTTP :8800"| D["Dashboard servisi<br/>cafe.dashboard.serve"]
    D <-->|"yerel bağlantı<br/>start / stop / pause / info / next"| A["Analiz servisi (GPU)<br/>cafe.analysis.service"]
    A <-->|"süreç kuyrukları"| I["Kimlik süreci (CPU)<br/>cafe.analysis.live_direct"]
    F["dashboard/clips ve scenes/<br/>kareler, kalibrasyon, bölgeler"] --> A
    A -->|"biten oturum"| O["outputs/dashboard/sessions"]
    O --> D
    X["cafe.offline<br/>çevrimdışı işler"] --> M["outputs/multicam"]
    F --> X
```

| Parça | Görevi |
|---|---|
| `cafe/analysis` | Klibin dört kamerasını işler, kararları verir, oturumu kaydeder. GPU'yu yalnız bu süreç kullanır |
| `cafe/dashboard` | Arayüzü ve kayıtlı oturumları sunar, canlı istekleri analize iletir. Torch yüklemez |
| `cafe/offline` | Aynı çekirdekle, kesidin tamamını görerek sonuç videoları üretir. Canlı sistemden önce kurulmuştur; dashboard ona bağlı değildir, ileride kaldırılabilir |
| `cafe/tools` | Kalibrasyon, bölge çizimi, klip hazırlama |
| `cafe/core` | Hepsinin kullandığı takip, kimlik, istatistik ve aktivite kodu |

**Bağımlılık kuralı:** `core` diğerlerinin hiçbirini import etmez; `analysis`, `dashboard` ve `offline` yalnız `core`'u
kullanır. Tek istisna `tools/run_clip`'tir: hazırladığı klibi çevrimdışı takibe verir. Dashboard analizi import etmez,
yalnız mesaj gönderir.

**Servislerin yaşamı:** dashboard, analiz servisini ilk "start" isteğinde başlatır. Servis yalnız bu bilgisayardan,
her açılışta yeniden üretilen bir anahtarla erişilir. Dashboard kapanınca servis de kapanır. Servis çökerse arayüz ayakta
kalır, hatayı gösterir; sonraki "start" servisi yeniden açar.

## 2. Canlı pipeline

```mermaid
flowchart TD
    K["4 kamera, 5 FPS<br/>senkron kareler"] --> P["Poz tespiti<br/>YOLO26s-pose"]
    P --> R["Görünüş vektörü<br/>OSNet-IBN, 512"]
    R --> T["Kamera başına takip<br/>Deep OC-SORT + Relinker"]
    P --> T
    T --> L["Duruş<br/>LSTM: oturuyor / ayakta"]
    L --> Z["Bölgeler<br/>masa, sıra, kasa, personel"]
    Z --> G["Kalibrasyonla zemin planı<br/>kameralar arası 3B kanıt"]
    G --> N["Kimlik süreci<br/>live_tracker: ortak numara"]
    N --> S["Masa ve sıra kararları<br/>son 30 sn"]
    N --> E["Grup aktivitesi<br/>GroupNet"]
    S --> E
    S --> Y["Yayın, 10 sn gecikmeli<br/>görüntü + kutular + durum"]
    E --> Y
    N --> Y
    Y --> W["Dashboard"]
    Y --> C["Oturum kaydı"]
```

| Adım | Kod | Açıklama |
|---|---|---|
| Orkestrasyon | `analysis/session.py` | İş parçacıkları; poz ve ReID önden okunur, takiple üst üste çalışır |
| Takip | `analysis/tracking.py`, `core/tracking/` | Kamera başına yerel iz, duruş, masa ataması |
| Numara | `analysis/id_link.py`, `analysis/live_direct.py`, `core/multicam/live_tracker.py` | Ayrı süreçte, kare kare ortak numara |
| Kararlar | `analysis/decisions.py` | Her 10 karede bir, son 30 sn üzerinde masa / sıra ve aktivite |
| Yayın | `analysis/composer.py`, `analysis/broadcast.py` | Karenin görüntüsü ve durumu, kaynak hızında |
| Kayıt | `analysis/recording.py`, `core/results/build.py` | Biten oturumun dashboard dosyaları |

**Neden 10 sn gecikme:** numara ve masa kararları karenin 10 sn sonrasını da görerek kesinleşir. Kısa süreli karışmalar
ekrana çıkmadan düzelir.

### Kameralar arası kimlik

Kameralar ortak bir zemin planına kalibre edilmiştir. İki kameradaki kutunun aynı kişi olup olmadığına iki kanıt karar verir:
- **Geometri:** eklem noktaları iki kameradan üçgenlendiğinde tutarlı mı?
- **Görünüş:** ReID vektörleri benziyor mu?

| Yöntem | Ne zaman | Nasıl |
|---|---|---|
| `live_tracker.py` (`direct`) | Dashboard | Kare kare; yanlış numarayı yayın gecikmesi içinde düzeltir |
| `windowed_ids.py` (`window`) | Yalnız API seçeneği | 10 sn'de bir, son 90 sn'yi yeniden kümeler |
| `tracklet_ids.py` | Çevrimdışı | Kesit bitince bütün yerel izleri birlikte kümeler (GAEC). Ağırlıklar her kesitin kendi verisinden, etiketsiz öğrenilir |

Personel, mekânın görünüş kaydından (`staff.json`) ya da kasa arkasında geçirdiği süreden bulunur; müşteri sayılmaz.

### Masa ve sıra kuralları

- **Masa:** oturan kişi, onu gören kameraların oyuyla bir masaya atanır; en kısa oturuş 5 sn. Son kişi kalkınca masa kısa bir
  bekleme süresinden sonra boş sayılır (`TABLE_EMPTY_SEC`).
- **Sıra:** masada olmayan ve sıra bölgesinde en az 9 sn kalan kişi bekliyor sayılır.

## 3. Çevrimdışı pipeline

```mermaid
flowchart LR
    A["İlk geçiş<br/>poz, ReID, yerel takip,<br/>3B kanıt"] --> B["Ortak kimlik<br/>tracklet_ids: bütün kesit"]
    B --> C["Personel<br/>birleştirme"]
    C --> D["Masa ve sıra<br/>istatistikleri"]
    D --> E["Grup aktivitesi<br/>GroupNet"]
    E --> F["tracks.csv, stats/,<br/>activity.csv, videolar"]
```

Canlıyla aynı modelleri kullanır. Fark, kimliğin klibin sonunu da bilerek verilmesidir.

## 4. Grup aktivitesi

İki parçadan oluşur: **kurallar** grupları kurar, **GroupNet** masadaki grubun ne yaptığını tahmin eder.

```mermaid
flowchart TD
    K["Kişinin iskeleti<br/>5 FPS"] --> F["Kare özellikleri<br/>79 özellik + 52 geçerlilik maskesi"]
    F --> W["5 sn'lik pencere<br/>25 kare x 131"]
    W --> C["Kişi kodlayıcısı<br/>2 x Conv1d + BiLSTM + havuz + FC"]
    C --> H["Kişi gömmesi, 128"]
    Q{"Kişi nerede?"} -->|"masada"| G["Aynı masadakiler = 1 grup"]
    Q -->|"sırada, en az 9 sn"| QU["Queueing"]
    Q -->|"hiçbiri"| OT["Other"]
    H --> G
    G --> AT["Grup başlığı<br/>4 kafalı self-attention + havuz"]
    AT --> PR["Working / Eating / Fighting /<br/>Queueing / Other olasılıkları"]
    PR --> CM["Kameraların birleşimi<br/>görünürlük ağırlıklı"]
    CM --> SM["Yumuşatma<br/>sınıf en az 3 sn sürer"]
```

- **Özellikler** (`core/activity/features/`): üst gövde noktaları (27), duruş ve kol geometrisi (19), hareket (7), en yakın
  kişiyle ilişki (3), zamansal özetler (5), bacak (18). Görünmeyen değer maskelenir.
- **Neden attention:** bir grubun aktivitesi üyelerin birlikte yaptığından çıkar; örneğin Fighting iki kişinin karşılıklı
  hareketidir.
- **Boyut:** 205.127 parametre. Kodlayıcının bir de duruş başlığı vardır; canlı ve çevrimdışı akışta duruş LSTM'den gelir.
- **Kod:** `core/activity/model.py` (ağ), `core/activity/groups.py` (ortak adımlar), `analysis/decisions.py` (canlı),
  `core/activity/report.py` (çevrimdışı). Katman ayrıntıları: [docs/activity_architecture.md](docs/activity_architecture.md).
- Eğitim kodu bu repoda değildir.

**Sınıflar.** Veri setindeki 7 etiket 5 sınıfa iner:

| Veri seti | Bizim sınıf |
|---|---|
| Working | Working |
| Eating | Eating |
| Fighting | Fighting |
| Queueing, Ordering | Queueing |
| Taking selfie, Individual (grupta olmayan) | Other |

## 5. Sonuçlar

### Grup aktivitesi (GroupNet + gruplama kuralları)

| | Working | Eating | Fighting | Queueing | Other | **Ortalama** |
|---|---|---|---|---|---|---|
| **F1** | .880 | .782 | .831 | .933 | .920 | **.869** (%95: .859–.879) |

**Bu F1 ne anlama gelir?**
- **F1**, kesinlik ile duyarlılığın dengeli ortalamasıdır; 1 kusursuzdur. *Kesinlik*: "Eating" denen kişilerin ne kadarı
  gerçekten yiyor? *Duyarlılık*: gerçekten yiyenlerin ne kadarı bulundu?
- **Sayılan birim** bir kişinin 5 saniyelik penceresidir. Her pencerede sistemin o kişiye verdiği aktivite gerçek olanla
  karşılaştırılır.
- **.869**, beş sınıfın F1'lerinin eşit ağırlıklı ortalamasıdır; az görülen sınıflar da eşit sayılır.
- **Uçtan uca gruplama dahildir:** kimin hangi grupta olduğunu da sistem bulur, hazır verilmez.
- **Test verisi:** F mekânından 65, C mekânından 37 klip, dörder kamera; eğitimde kullanılmadılar.
- **Etiketler:** veri seti yalnız gruptaki kişilere aktivite etiketi verir. Grupta olmayanlardan 300 kişi örneklenip elle
  etiketlendi ve sayıya ağırlıklarıyla katıldı.

Karışıklık matrisi (ağırlıklı pencere; satır gerçek, sütun tahmin):

| | Working | Eating | Fighting | Queueing | Other |
|---|---|---|---|---|---|
| **Working** | 6614 | 516 | 74 | 27 | 345 |
| **Eating** | 567 | 3727 | 18 | 7 | 229 |
| **Fighting** | 68 | 161 | 2357 | 23 | 251 |
| **Queueing** | 73 | 0 | 7 | 5741 | 570 |
| **Other** | 125 | 580 | 358 | 112 | 14829 |

Gruplar arasındaki en belirgin karışma Eating ile Working arasındadır.

Okurken bilinmesi gerekenler:
- Kişi kutuları ve kimlikleri veri setinin etiketlerinden alındı; takip hataları bu skora dahil değildir.
- 300 kişinin etiketi model tahmininin elle onaylanmasıyla kondu; skor bir miktar iyimser olabilir.
- Skor, o dönemki tek kameralı gruplama kurallarıyla ölçüldü (bu kurallar artık repoda değildir). Bugünkü çok kameralı
  akış grupları `table_stats.py` ile kurar; bu hâliyle uçtan uca aktivite skoru ölçülmedi.
- Tek eğitim tohumu; eğitim ve test aynı iki mekândandır.

### Duruş (GroupNet'in duruş başlığı)

| | Oturuyor | Ayakta | Makro F1 |
|---|---|---|---|
| F1 | .951 | .863 | **.907** |

Masa kararlarında kullanılan duruş LSTM'inin ayrı bir test skoru bu repoda kayıtlı değildir.

### Kameralar arası kimlik

Çevrimdışı, gerçek etiketli E kesitleri (E_s03 ayar sırasında kullanılmadı):

| | E_s01 | E_s02 | E_s03 | Toplam |
|---|---|---|---|---|
| IDF1 | .952 | .976 | .978 | **.969** |

Canlı ve çevrimdışı, 12 kesit:

| | Canlı takip (v19) | Çevrimdışı |
|---|---|---|
| Kalıcı numara değişimi (toplam) | 71 | 67 |
| Kameraların farklı numara gösterme payı | .117 | referans (0) |
| IDF1, gerçek etiketli E kesitleri | yaklaşık .96 | .97 |
| Klip ortasında giren kişiye yeni numara (40 yapay durum) | .913, 2 hatalı | – |

- Canlı takibin ayarları bu 12 kesitte seçildi; bağımsız test kesiti yoktur.
- Uyuşmazlık, çevrimdışı sonuca göre ölçülür; o da hatasız değildir.
- `cafe/analysis/duzeltmeler.json` elle yazılmış numara düzeltmeleridir ve takip başarısı değildir. Ölçümde
  `outputs/live_ids/*.csv` içindeki `tracker_id` kullanılır.

### Hız

RTX 3060 Laptop'ta dört kamera birlikte yaklaşık 4–5 kare/sn (kaynak 5 kare/sn). İlk analizde modellerin yüklenmesi ek süre
alır.

### Masa segmentasyonu (`best_table_seg.pt`)

Çalışan sistemde kullanılmaz; masalar elle çizilmiş bölgelerden gelir.

| Kesinlik | Duyarlılık | F1 | mAP50 |
|---|---|---|---|
| .970 | .956 | .96 | .962 |

### Ölçülmeyenler

Masa doluluğunun etiketi yoktur. Poz tespitinin bu kesitlerdeki ayrı doğruluk skoru bu repoda kayıtlı değildir.
