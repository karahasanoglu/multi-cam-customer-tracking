# Landmark işaretleme rehberi (E_s01, dört kamera)

Bu adımda dört kameranın arka plan görüntüsüne sabit noktalar ve çizgiler işaretlenir. `tools/bundle_calib.py` bu
işaretlerden her kameranın konumunu, açısını, odağını ve lens bozulmasını birlikte çözer. Zemin homografisi buradan
çıkar. Kafeye gitmeye gerek yoktur.

Tahmini süre 2–3 saat. Araç her tıklamayı anında `configs/E_s01_landmarks.json` dosyasına kaydeder. Ara verip
kaldığınız yerden devam edebilirsiniz.

## Başlatma

Proje klasöründen, projenin `venv` ortamıyla çalıştırın. Sistemdeki `python`'da pencere desteği olmayan
`opencv-python-headless` kurulu olduğu için araç onunla açılmaz.

```powershell
venv\Scripts\python.exe tools/landmark_tool.py --seq E_s01
```

İki pencere açılır:
- **landmarks:** Dört kamera 2×2 ızgarada: üst sol cam13, üst sağ cam14, alt sol cam15, alt sağ cam16.
- **zoom:** Izgarada tıkladığınız bölgenin 3 kat büyütülmüş, tam çözünürlüklü hali.

Bir noktayı koymak iki adımdır:
1. Izgarada yaklaşık yere tıklayın. Bölge zoom penceresinde açılır.
2. Zoom penceresinde tam noktaya tıklayın.

| Tuş | İş |
|---|---|
| `f` `t` `v` `s` `l` `d` | Açılacak yeni öğenin türü (aşağıdaki tablo) |
| `n` | Seçili türde yeni öğe aç |
| `[` `]` | Grup numarası (yalnız T ve V için) |
| `,` `.` | Önceki / sonraki öğeye geç (eksik kamerayı sonradan eklemek için) |
| `z` | Son tıklamayı geri al |
| `x` `x` | Seçili öğeyi sil |
| `b` | Arka plan ↔ gerçek kare (arka planda bir yer bulanıksa) |
| `-` `=` | Önceki / sonraki kare |
| `q` | Çık |

## Temel kural

**Bir öğe = tek bir fiziksel nokta.** Önce `n` ile öğeyi açın. Sonra aynı noktayı göründüğü **her** kamerada
işaretleyin. Görünmediği kamerayı atlayın. Bir sonraki noktaya geçmeden `n` ile yeni öğe açın.

Bir noktayı iki kamerada işaretlemek, iki ayrı noktayı birer kamerada işaretlemekten çok daha değerlidir. Hesap,
kameraları ortak noktalar üzerinden birbirine bağlar. Yalnız bir kamerada görünen nokta yine de işe yarar, ama
yalnız türü F (zemin) ya da T (masa üstü) ise.

## Öğe türleri

| Tür | Ne | Örnek | Not |
|---|---|---|---|
| **F** | Zemine değen nokta (yükseklik 0) | Masa ayağının zemine değdiği yer, buzdolabının alt köşesi, vantilatör tabanının merkezi, bank kaidesinin zemin köşesi | En değerli tür. Ayağın gölgesine değil, temas noktasına tıklayın. |
| **T** | Masa üstü noktası | Masa üstünün köşesi, masadaki telefonun köşesi, şeker kâğıdı | Aynı masadaki noktalara aynı grup numarasını verin. Grup 1: **orta masa**; yüksekliği 0,74 m varsayılır ve ölçeği bu verir. |
| **V** | Dikey bir şeyin alt ya da üst ucu | Vantilatör direğinin altı ve üstü, buzdolabı dikey kenarının altı ve üstü | Aynı dikey çizginin iki ucuna aynı grup numarasını verin. Her V grubu kendi numarasıyla. |
| **S** | Yüksekliği bilinmeyen sabit nokta | Buzdolabı üst köşesi, pencere çerçevesi köşesi, raf köşesi, lamba | Birden çok kamerada görünmezse işe yaramaz. |
| **L** | Zemin üzerindeki düz çizgi | Bankın zemine değen ön kenarı, paravanın zemin çizgisi, duvar–zemin birleşimi | Her kamerada çizginin üzerinde iki uç tıklayın. İki kameranın çizginin aynı parçasını görmesi gerekmez. |
| **D** | Dikey düz çizgi | Pencere çubuğu, paravan kenarı, kapı kasası, buzdolabı kenarı, duvar köşesi | Her kamerada iki uç. Bir kamerada görünmesi de yeter; kamera açısını sabitler. |

Grup numarası öğe açılırken alınır. Önce `[` `]` ile grubu seçin, sonra `n`'e basın.

## Hedef sayılar

- Kamera başına en az **15 nokta**.
- Her kamera çifti arasında en az **8 ortak nokta**. Özellikle **cam13–cam15, cam13–cam16, cam14–cam15, cam14–cam16**:
  bunlar zor çiftler ve hesabın asıl ihtiyacı.
- En az üç yükseklik düzeyi: zemin (F), masa üstü (T), daha yüksek (S/V üst uçları: buzdolabı tepesi, vantilatör başı).
- Noktalar görüntünün her yerine yayılsın: orta, sol, sağ, ön, arka. Hepsini orta masaya koymayın.
- 8–12 zemin çizgisi (L).
- Kamera başına en az 10 dikey çizgi (D).

## Karşılıklı kameralarda aynı noktayı bulmak

cam13 ve cam14 odaya cam15 ve cam16'nın karşısından bakar. Bu yüzden sağ-sol ve ön-arka ters döner. Orta masanın uzak sol
köşesi karşı kamerada yakın sağ köşedir.

Yön bulmak için orta masanın üstündeki eşyaları kullanın: telefonlar, şeker kâğıtları, kart. Dört kamerada da
görünürler ve sabittirler. Önce bunları işaretleyin. Sonra masa köşelerini telefona göre eşleyin ("telefonun
yanındaki köşe" gibi).

Emin olmadığınız bir eşlemeyi koymayın. Yanlış eşleşmiş tek bir nokta, eksik on noktadan daha zararlıdır.

## Aday yapılar

Koordinatlar ham görüntüde yaklaşık bölgelerdir (x, y piksel; görüntü 1920 × 1080). Tam yeri zoom penceresinde siz
bulun.

| Yapı | cam13 | cam14 | cam15 | cam16 | Ne işaretlenir |
|---|---|---|---|---|---|
| **Orta masa** (telefon, şeker kâğıtları) | x 900–1240, y 410–580 | x 830–1310, y 400–600 | x 870–1190, y 320–480 | x 570–945, y 320–500 | T grup 1: 4 üst köşe ve masadaki eşyalar. F: görünen ayak temasları. |
| **Uzun çıtalı masa** (bankın önü) | uzakta, x 1170–1460, y 300–440 | x 540–820, y 340–450 | ön plan, x 500–1000, y 580–930 | x 965–1500, y 485–900 | T grup 2: köşeler. F: ayaklar. |
| **Buzdolabı** (krem renkli) | ön plan, x 480–960, y 750–1080 | görünmüyor | x 935–1045, y 130–340 | x 145–330, y 225–530 | S: üst köşeler. F: alt köşeler (zemin teması görünüyorsa). D: dikey kenarlar. |
| **Ayaklı vantilatör** | x 1100–1160, y 215–370 | x 160–290, y 380–655 | görünmüyor | x 1625–1765, y 345–650 | F: taban merkezi. V grubu: direğin altı ve üstü. S: pervane merkezi. |
| **Ahşap bank / niş çerçevesi** | sağ üst, x 1150–1600, y 35–440 | sol üst, x 140–810, y 10–560 | sol alt köşe, x 0–200, y 470–1080 | sağ kenar, x 1640–1920 | L: bankın zemine değen ön kenarı. S: çerçeve köşeleri. |
| **Beyaz paravanlar** | (siyah panel paravanın arka yüzü olabilir; emin değilseniz kullanmayın) | x 900–1410, y 0–500 | sol, x 0–740, y 0–620 | sol kenar, x 0–330 | L: paravanın zemin çizgisi. D: panel kenarları. |
| **Pencere ızgarası** | görünmüyor | görünmüyor | x 1080–1520, y 0–240 | x 260–730, y 0–290 | S: ızgara köşeleri (cam15–16 bağı). D: dikey çubuklar. |
| **Pencere önündeki ahşap kasa** | — | — | x 1215–1305, y 260–405 | x 540–665, y 265–360 | S / T (kendi grubunda): üst köşeler. F: alt köşeler. |
| **Katlanır çıtalı küçük masalar** | var | var | x 1355–1565, y 490–630 | x 1065–1245, y 300–390 | Yalnız aynı masa olduğundan eminseniz. T (her masaya ayrı grup), F ayaklar. |
| **Beyaz sıva duvar** | sağ, x 900–1100 | — | — | sağ, x 1300–1860 | L: duvar–zemin birleşimi. D: duvar köşesi. |
| **Kapılar ve tezgâh** | — | sağ, x 1450–1920, y 0–450 | — | — | D: kapı kasaları (yalnız cam14 için yön). |

## Kaçınılacaklar

- **İnsan hayaletleri.** Arka plan birçok karenin ortancası. Uzun süre aynı yerde oturan kişiler yarı saydam görünür
  (örneğin cam14 sağda). Oradaki noktaları kullanmayın; gerekirse `b` ile gerçek kareye geçin.
- **Sandalyeler.** Sandalyeler sekans boyunca yer değiştirir. Hiç kullanmayın.
- **Parlak zemindeki yansımalar.** Yansıyan nokta gerçek nokta değildir. Ayağın kendisine tıklayın.
- **Bir yüzün arkası.** Karşı kamera bir köşenin arka yüzünü görüyor olabilir. Köşenin gerçekten aynı fiziksel köşe
  olduğundan emin olun.
- **Görüntü kenarının son 30 pikseli.** Lens bozulması orada en büyük.

## Bittiğinde

Bana "işaretleme bitti" deyin. Ben şunları yapacağım:
1. `tools/bundle_calib.py` ile kalibrasyonu çözerim.
2. Araç yeniden açıldığında her noktanın yanında kırmızı bir artı ve hata (px) görünür. 10 px'ten büyük hatalar büyük
   olasılıkla yanlış eşleşmedir. Size listesini veririm; düzeltirsiniz.
3. Doğrulama (`tools/validate_calib.py`) sonuçlarını raporlarım.
