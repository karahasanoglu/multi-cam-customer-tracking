# Mimari

Sistemin iki parçası var:
- **GroupNet:** öğrenilen model. Kişi başına posture, grup başına aktivite tahmin eder.
- **Kural katmanı:** grupları kurar. Oturanları masalarına toplar, ayaktakileri kuyruk bölgesine göre Queueing ya da
  Other yapar.

Kod: `cafe/activity/model.py` (GroupNet), `cafe/activity/features/` (özellik ve pencere), `cafe/activity/grouping/common.py`
(model yükleme, normalizasyon). Çok kameralı akışta gruplar ve kararlar `cafe/multicam/table_stats.py` ve
`cafe/multicam/activity.py` ile kurulur.

## Temel pipeline

```mermaid
flowchart LR
    A["Kamera<br/>karesi"] --> B["Pose + takip<br/>YOLO pose, ReID,<br/>Deep OC-SORT"]
    B --> C["Özellikler<br/>25 karelik<br/>kişi penceresi"]
    C --> D["GroupNet<br/>kodlayıcı"]
    D --> E["Posture<br/>Sitting / Standing"]
    E --> F{"Gruplama<br/>masa / kuyruk<br/>bölgesi"}
    F --> G["GroupNet<br/>grup başlığı"]
    F --> H["Kural<br/>Queueing / Other"]
    G --> I["Yumuşatma"]
    H --> I
    I --> J["Kişi başına<br/>aktivite"]
```

Ayrıntılar aşağıdaki diyagramlarda.

## Uçtan uca akış

```mermaid
flowchart TD
    F[Kamera karesi<br/>5 fps] --> P[YOLO pose<br/>yolo_26s_pose_ft_nonhuman]
    P --> R[OSNet ReID<br/>osnet_x1_0_cafe]
    P --> T
    R --> T[Deep OC-SORT + Relinker<br/>track ID]
    T --> FE[Kare özellikleri<br/>79 özellik + 52 maske]
    FE --> W[25 karelik pencere<br/>5 sn, kişi başına]
    W --> E[GroupNet kodlayıcı<br/>128 boyutlu gömme]
    E --> PH[Posture başlığı<br/>Sitting / Standing]
    PH --> TA{Masaya atama<br/>Membership}
    TA -- masada --> G[Masa grubu<br/>aynı masadaki herkes]
    G --> GH[Grup başlığı<br/>attention + havuz]
    GH --> S[Yumuşatma<br/>son 10 pencere]
    TA -- masada değil --> Q{Kuyruk bölgesinde<br/>bekliyor mu?}
    Q -- evet --> QU[Queueing]
    Q -- hayır --> OT[Other]
    S --> OUT[Working / Eating / Fighting / Queueing / Other]
    QU --> OUT
    OT --> OUT
```

## Girdi: kişi penceresi

Her (track, kare) için `features/features.py` 79 özellik ve bir geçerlilik maskesi üretir. GroupNet'in girdisi
`(25 kare, 131)`:

| grup | sayı | içerik |
|---|---|---|
| üst gövde noktaları | 27 | baş, omuzlar, dirsekler, bilekler, kalçalar: x, y, güven (omuz ortasına göre, kutu yüksekliğiyle ölçekli) |
| duruş ve kol geometrisi | 19 | en-boy, gövde oranı, dirsek açıları, bilek omuz üstünde mi, bilek-baş mesafesi, baş eğimi, el-ağız ... |
| hareket | 7 | gövde, kutu ve bilek hızları, gövde ve bilek sarsıntısı (jerk), bilek hareket aralığı |
| komşuluk | 3 | en yakın kişiye mesafe, etkileşim, en yakın kişinin hareketi |
| zamansal özetler | 5 | el-ağız olayları, kol kaldırma oranı, başın aşağıda kalma ortalaması ... |
| bacak | 18 | diz ve ayak bileği noktaları, diz açıları, uyluk eğimi, ayak/diz kalçanın altında mı |
| maske | 52 | ilk 27 dışındaki her özelliğin geçerli olup olmadığı (0/1) |

- Maskelenen özellikler: bacak masa arkasında görünmüyorsa ya da tespit eşleşmediyse.
- Normalizasyon: geçerli değerler eğitim setinin ortalama ve sapmasıyla z-skora çevrilir, geçersiz olanlar 0 yapılır.

## GroupNet

```mermaid
flowchart TD
    subgraph ENC [Kişi kodlayıcısı - her üye için ayrı, ağırlıklar ortak]
        X["Pencere<br/>(25, 131)"] --> C1["Conv1d 131→64, k=3<br/>BatchNorm, ReLU, Dropout 0.2"]
        C1 --> C2["Conv1d 64→64, k=3<br/>BatchNorm, ReLU"]
        C2 --> L["BiLSTM 64+64<br/>(25, 128)"]
        L --> PL["Zaman üstünde ortalama ‖ maks<br/>(256)"]
        PL --> FC["Linear 256→128, ReLU<br/>Dropout 0.3"]
    end
    FC --> H["Kişi gömmesi h<br/>(128)"]
    H --> POS["Posture başlığı<br/>Linear 128→2"]
    POS --> PO["Sitting / Standing"]

    subgraph GRP [Grup başlığı - grup üyeleri birlikte]
        H1["h₁"] --> ATT
        H2["h₂"] --> ATT
        HN["hₙ"] --> ATT
        ATT["Multi-head self-attention<br/>4 kafa, 128 boyut"] --> NORM["Artık bağlantı + LayerNorm<br/>z = LN(h + attn(h))"]
        NORM --> GP["Üyeler üstünde ortalama ‖ maks<br/>(256)"]
        GP --> GL["Linear 256→5"]
    end
    H -. grubun her üyesi .-> H1
    GL --> ACT["Working / Eating / Fighting / Queueing / Other"]
```

Tensör boyutları (B kişi penceresi, G grup, N en büyük grup):

```
pencere          (B, 25, 131)
  Conv1d x2   -> (B, 25, 64)       zaman ekseninde 3 karelik çekirdek, uzunluk korunur
  BiLSTM      -> (B, 25, 128)      ileri + geri, 64'er
  ort ‖ maks  -> (B, 256)
  FC          -> (B, 128)          kişi gömmesi h
    posture   -> (B, 2)
  grupla      -> (G, N, 128)       boş yerler key_padding_mask ile maskelenir
  attention   -> (G, N, 128)       z = LayerNorm(h + MHA(h, h, h))
  ort ‖ maks  -> (G, 256)          yalnız gerçek üyeler üstünde
  grup        -> (G, 5)
```

- **Neden attention:** Bir grubun aktivitesi üyelerin birlikte yaptığından çıkıyor; Fighting'de iki kişinin karşılıklı
  hareketi gibi. Self-attention her üyenin gömmesini diğer üyelere göre günceller.
- **Ortalama ve maks havuzu birlikte:** Ortalama grubun genel halini, maks tek bir üyedeki güçlü işareti (biri yemek
  yiyor, biri kol sallıyor) taşıyor.
- **Değişken grup boyu:** 1 kişilik grup da aynı yoldan geçer; attention o zaman yalnız kendine bakar.

Parametre sayısı:

| katman | parametre |
|---|---|
| Conv1d + BatchNorm x2 | 37.824 |
| BiLSTM | 66.560 |
| FC | 32.896 |
| posture başlığı | 258 |
| multi-head attention | 66.048 |
| LayerNorm | 256 |
| grup başlığı | 1.285 |
| **toplam (eğitilen)** | **205.127** |

## Çıkarım kuralları (çok kameralı akış)

1. **Duruş:** kişinin duruşu, onu gören kameraların çoğunluğuyla belirlenir (`cafe/multicam/table_stats.py`).
2. **Masa:** oturan kişi ortak masa numarasına oyla atanır; en kısa oturuş 5 sn. Masa, üzerinde oturan biri varken
   dolu sayılır.
3. **Sıra:** masada olmayan kişinin ayak noktası sıra bölgesindeyse ve en az 8 sn kalırsa sırada bekliyor
   sayılır.
4. **Masa grubu:** aynı karede aynı masadaki kişiler bir grup olarak GroupNet grup başlığına girer; grubun olasılığı
   bütün üyelerine yazılır (`cafe/multicam/activity.py`). Masada olmayanlar Queueing ya da Other alır.
5. **Yumuşatma:** kişi ve masa başına ortalı yumuşatma ve en kısa parça kuralı; sonuç `activity.csv` ve
   `activity.mp4`.

GroupNet ağırlıkları `models/groupnet.pt`; eğitim kodu bu repoda değildir.
