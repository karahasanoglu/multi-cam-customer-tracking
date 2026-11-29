# Tek kamera pipeline değişiklikleri

28 Kasım 2026. Bu belge iki çalışma zamanı akışındaki davranış değişikliklerini ve uygulanan kontrolleri kaydeder. README'deki önceki model sonuçları tarihsel ölçümlerdir.

## Takip, duruş ve sahne

| Önceki davranış | Yeni davranış | Kod ve doğrulama |
|---|---|---|
| Aynalar, takipten sonra eleniyordu. | YOLO kutuları ve iskeletler aynı maske ile eleniyor. Kalan tespitler OSNet, tracker ve duruş modeline gidiyor. | `src/common.py`, iki `src/run_pose_*.py` girişi. Tamamı aynada olan tespitin boş kutu ve iskelet dizileri verdiği test edildi. |
| Harici videoların kutu yüksekliği her çözünürlükte 1080'e bölünüyordu. | Yalnızca duruş girdisinin x ve y koordinatları 1080 referans yüksekliğine ölçekleniyor. Güven değerleri korunuyor. Bölgeler, çizim ve CSV kaynak piksel koordinatlarını kullanıyor. | `src/lstm_posture.py`. Aynı pozun 720p ve 1080p özellikleri karşılaştırıldı. |
| Bir kimliğin gözlemleri arasında kaç kare kaçırıldığı bilinmiyordu. | Eksik gözlemden sonraki üç hareket özelliği sıfırlanıyor. Bekleyen etiket değişimi iptal ediliyor. En az 15 işlenmiş kare kaçırılmışsa geçmiş ve etiket yumuşatıcısı yeniden başlıyor. | `src/lstm_posture.py`. Kısa kesinti, 39 eksik kare ve geçmiş birleştirme test edildi. |
| Takip sonrası LSTM her kişi için ayrı çalışıyordu. | Aynı pencere uzunluğundaki kişiler birlikte işleniyor. Sonuçlar takip sırasına geri yazılıyor. Takip öncesi akış tek kareli tahmini sürdürüyor. | `src/lstm_posture.py`, iki giriş betiği. Toplu ve tekli çıkarımın sınıfları ve güvenleri karşılaştırıldı. |
| Geçici kimlik yeniden bağlandığında galeri taşınıyor, sahne ve duruş geçmişi geride kalıyordu. Çakışmada liste sırası belirleyiciydi. | Relinker kimlik birleşmelerini bildiriyor. Sayaçlar toplanıyor, kalıcı rol devralınıyor, yakın duruş gözlemleri sıralanıyor, masa yeniden kontrol ediliyor. Çakışmada en yakın zamanda görülen ham kimliğe, eşitlikte görünüş benzerliğine, son eşitlikte küçük ham ID'ye öncelik veriliyor. Önceki karelerde yazılmış CSV satırları ilk üretildikleri ID'yi taşır. | `src/reid.py`, `src/common.py`, `src/lstm_posture.py`. Geç bağlanma ve ters sırada gelen iki ham kimlik test edildi. |
| Geçmiş kimliklerin galerileri, sayaçları ve duruş durumları süresiz tutuluyordu. | Yeniden bağlama adayları yapılandırılan kısa aralıkla sınırlı. Tracker'ın geri getirebileceği kimlikler daha uzun saklanıyor. İki süre de aşıldığında kimliğe ait bellek bırakılıyor. Galeri uzunluğu sorgu penceresi ve galeri ayarına göre sınırlı. | `src/reid.py`, `src/common.py`, `src/lstm_posture.py`. Süresi dolan kimliklerin temizlenmesi test edildi. |
| Personel gözlemleri kısa takip filtresinden sonra sayılıyor, alan dışına çıkıldığında etiket düşüyordu. | İlk gözlemden itibaren sayım yapılıyor. En az 10 alan içi gözlem ve toplamda en az %80 oranla personel rolü kazanılıyor. Aynı kimlik rolü alan dışında koruyor ve masa sayımından çıkıyor. | `src/common.py`. İki kimliğin sayaçlarının birleşmesi, 10. gözlem ve alan dışına çıkış test edildi. |
| Gözlem kesintisinden sonra eski masa ataması güncel konumda gecikmeli bırakılabiliyordu. | Dönüşte veya kimlik birleşmesinde eski masanın yakınlığı kontrol ediliyor. Uzaksa eski atama siliniyor ve güncel duruşla olağan masa seçimi çalışıyor. | `src/common.py`, `src/zones.py`. Aynı masaya kısa dönüş ve 39 eksik kare sonra başka masaya dönüş test edildi. |
| Kasa kuralının ve etiket yumuşatmanın etkisi CSV'de görünmüyordu. | `--debug-decisions` her takip gözlemi için ham duruşu, model güvenini, kasa kuralının ham etiketi değiştirip değiştirmediğini, son duruşu, sahne durumunu, atanmış masayı ve kutu merkezinin bu masaya piksel uzaklığını kaydeder. Masa yoksa uzaklık boştur. | `src/common.py`, `src/lstm_posture.py`, iki giriş betiği. İki gerçek model çalıştırmasında `decisions.csv` okundu. |

## Kaynak, bölgeler ve çıktılar

| Önceki davranış | Yeni davranış | Kod ve doğrulama |
|---|---|---|
| Harici video sabit tam sayı adımıyla seyreltiliyordu. | Kaynak zamanına göre yaklaşık 4,995 FPS örnekleniyor. Daha yavaş videoda her kare bir kez işleniyor. Video zaman damgası ilerlemiyorsa kaynak FPS ile zaman hesaplanıyor. Veri seti modunda sekansın bütün kareleri ve klip sınırı tekrarları korunuyor. | `src/runtime_io.py`. 2 ve 12 FPS kaynaklarda seçilen kareler, süreler ve kaynak kapatma test edildi. |
| Harici videoda bölgeler boştu. | `--zones` ile dosya verilebilir. Dosyadaki bilinen görüntü boyutu kaynakla uyuşmazsa işlem durur. Eski dosyada boyut bilgisi yoksa koordinatlar kaynak pikseli kabul edilir. | `src/common.py`, `src/zones.py`. Boyut uyuşmazlığı test edildi ve 24 eski bölge dosyası açıldı. |
| Masa numarası çokgenin listedeki sırasına bağlıydı. | Eski masalar mevcut sıra numarasını alır. İlk kayıtla bu numara dosyaya yazılır. Düzenleyici yeni masaya artan bir ID verir, diğer masalar silme veya taşıma ile yeniden numaralanmaz. Masa seçimi, çizim ve doluluk CSV'si aynı ID'yi kullanır. | `src/zones.py`, `tools/zone_tool.py`, `tools/zone_tool.html`. İlk masa silindikten sonra ikinci masanın ID'sinin korunması test edildi. |
| Bölge aracı eski çıktı yoluna bakıyor ve çizimleri sınırlı kontrol ediyordu. | İlk kare önerisi `outputs/pose_tracking_lstm/<sekans>_camXX/tracks.csv` üzerinden hesaplanır. Düzenleyici görüntü boyutunu kaydeder, yinelenen masa ID'sini, geçersiz türü veya yeni çizilmiş geçersiz dörtgeni bildirir. Kayıt önce geçici dosyaya yapılır. Eski çizimlerin çalışma zamanındaki dışbükey zarfı korunur. Düzenleyici değişmeden bırakılan eski çokgeni kabul eder. | `src/zones.py`, `tools/zone_tool.py`, `tools/zone_tool.html`. Yerel HTTP üzerinden kayıt ve geri okuma doğrulandı. Yinelenen ID isteğine 400 döndü ve önceki dosya korundu. Eski geometriler ve JavaScript sözdizimi de kontrol edildi. |
| CSV'ler bellekte tutulup işlem sonunda yazılıyor, aynı hedefte önceki video erken aşamada değiştirilebiliyordu. | Satırlar kare kare çalışma klasörüne yazılır. Başarılı çalışma standart hedef adına taşınır. Aynı adda önceki çalışma varsa `_previous_<kod>` ile korunur. `q` ile kapanış ayrı bir `_partial_<kod>` klasörü üretir. İşleme hatasında geçici klasörde hata bilgisi kalır. | `src/common.py`, `src/runtime_io.py`. Kısmi kapanış, yazıcı hatası ve başarılı çıktı yayımlandığında önceki sonucun korunması test edildi. |
| Boş giriş ve video yazıcısı sorunları sonradan belirsiz hatalara yol açabiliyordu. | Girişin açılması, FPS, ilk kare, JPEG okuma, kare sırası, görüntü boyutu ve video yazıcısı kontrol edilir. Okuma ve yazma kaynakları kapanışta bırakılır. | `src/runtime_io.py`, `src/common.py`. Bozuk JPEG ve açılamayan yazıcı test edildi. |
| Tek FPS sayacı yalnızca işlem döngüsünün bir bölümünü ölçüyordu. | `inference_fps` tespit, görünüş, takip ve duruş adımlarını ölçer. `end_to_end_fps` ilk kareyi okumaya başlamaktan çıktı akışlarını kapatana kadar geçen süreyi, model kurulumu dahil, kullanır. FPS hesabı sabit miktarda bellek kullanır. `run.json` model yollarını, kaynak ve bölge yolunu, çözünürlüğü, eşikleri, tracker ayarlarını, cihazı, kare sayısını ve durumu kaydeder. | `src/common.py`, `src/runtime_io.py`. İki çıktının kayıt sayıları ve tamamlanma durumu denetlendi. |
| BoxMOT ana kurulum listesinde ve ayrı kurulum adımında yer alıyordu. OSNet eksik anahtarları sessizce geçebiliyordu. | BoxMOT yalnızca sabitlenmiş ayrı adımda kurulur. Kullanılan Rich ve PyYAML bağımlılıkları listede açıktır. OSNet sınıflandırıcı dışındaki eksik veya beklenmeyen anahtarları reddeder. Tracker'ın özel çağrısından dönen tespit indeksleri kontrol edilir. | `requirements.txt`, `README.md`, `src/reid.py`, `src/common.py`. Ayrı CPU ortamında BoxMOT 26.0.0 ve gerçek model ağırlıklarıyla iki giriş betiği çalıştırıldı. |

## Kullanım ve dosya biçimi

```powershell
python src/run_pose_tracking_lstm.py --seq F_s01 --cam 5
python src/run_pose_lstm_tracking.py --video kayit.mp4 --zones kamera.json --debug-decisions
python -m unittest discover -s tests -v
```

`tracks.csv` ve `tables.csv` sonuna `source_frame` ve `source_time_sec` eklenir. `frame` işlenmiş akışta, `source_frame` kaynak dosyada 1'den başlar. Veri setinde kaynak, kliplerden oluşturulan sekansın kendisidir. `source_time_sec` saniye cinsindendir. Örneğin 12 FPS videoda ikinci işlenen kare 4. kaynak karesi olabilir ve kaynak zamanı 0,25 saniyedir.

Yeni bölge dosyası eski `type` ve `points` alanlarını korur. `image_size` genişlik ve yükseklik sırasını kullanır. `id` masanın kalıcı numarası, `next_table_id` düzenleyicinin sıradaki numarasıdır.

```json
{"image_size":[1920,1080],"next_table_id":8,"zones":[{"type":"table","id":7,"points":[[100,100],[200,100],[200,180],[100,180]]}]}
```

## Doğrulama

- `tests/test_runtime.py` içindeki sekiz çalışma zamanı testi geçti. Testler geçici dosya ve klasör kullanır.
- Gerçek model kontrolü Python 3.12, BoxMOT 26.0.0 ve CPU ile, proje çıktılarından ayrı bir geçici klasörde yapıldı. `F_s01/cam05` kaynağının ilk sekiz karesi ve o kameranın bölge dosyası kullanıldı.
- **Her iki pipeline için** çıktı videosu yeniden çözüldü. 8 video karesi, 66 kişi satırı, 56 masa satırı (7 masa × 8 kare) ve 88 karar satırı bulundu. Kaynak kareleri ile zamanları kontrol edildi. `run.json` sekiz kare ve `complete` durumunu bildirdi.
- Sekiz karelik kontrol işlev doğrulamasıdır. GPU performansı, yeni takip doğruluğu veya masa doluluğu doğruluğu ölçülmedi. Eğitim ve değerlendirme betikleri, kayıtlı ağırlıklar ve projeyle gelen deney çıktıları üzerinde değişiklik yapılmadı.
