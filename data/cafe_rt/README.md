# cafe_rt: Café realtime test subset

Orijinal `Cafe_Dataset.zip`'ten `scripts/build_subset.py` ile üretildi. Eğitim yok; amaç single- ve multi-camera
tracking + eylem tespiti pipeline'ını gerçek zamanlı akış gibi test etmek.

## İçerik
- **6 sekans**, her biri **9 ardışık klip ≈ 60 sn**, mekânın **4 kamerasının hepsi**.
- 5 FPS (29.97 / 6), 1920x1080. Toplam ~4.2 GB.

| Split | Mekân | Kameralar | Sekanslar (klipler) |
|---|---|---|---|
| dev | E | 13–16 | E_s01 (23–31), E_s02 (324–332), E_s03 (130–138) |
| test | F | 5–8 | F_s01 (23–31), F_s02 (183–191), F_s03 (526–534) |

Sekans seçimi: 4 kamerada da 6 adımlı örnekleme + GT var, Queueing/Ordering içeriyor. Ayrıntılar `meta/sequences.csv`.

## Yapı
```
cafe_rt/
├── meta/
│   ├── places.json        # mekân → split, kameralar
│   ├── sequences.csv      # sekans özeti: kare, süre, ID sayısı, sınıf dağılımı
│   ├── classes.json       # GT sınıf id → ad (ann.json'dan çıkarıldı)
│   └── cameras/camXX.json # çözünürlük, fps (ileride: sıra/kasa poligonu, masa kutuları)
├── splits/{dev,test}.txt
└── sequences/<seq>/
    ├── clip_map.csv       # sekans karesi → orijinal klip, orijinal kare, yaklaşık zaman (sn)
    └── camXX/
        ├── frames/000001.jpg …   # kare i = 4 kamerada aynı an
        ├── video.mp4             # 5 FPS (mpeg4)
        ├── gt/gt.txt             # MOT: frame,id,x,y,w,h,1,1,1 (piksel)
        ├── activity.csv          # frame,id,group,class_id,class_name
        └── seqinfo.ini           # TrackEval / MOTChallenge
```

Sınıflar: 1 Queueing, 2 Ordering, 3 Eating/Drinking, 4 Working/Studying, 5 Fighting, 6 TakingSelfie, 7 Individual.

## Doğrulamalar
- **Klipler ardışık:** GT kutularında klip k sonu ile k+1 başı arasındaki IoU medyanı 0.92 (klip içi 0.955).
- **Kameralar senkron:** Aynı klip ve kare numarası 4 kamerada aynı an. Görsel olarak kontrol edildi
  (aynı kişinin eğilmesi / kalkması 3 kamerada aynı karede).
- **ID'ler sekans boyunca tutarlı:** Klip sınırında örnek kontrol edildi (F_s01 cam05, kare 34→35 ve 163→164).

## Bilinmesi gerekenler
- **GT ID'leri bu script tarafından bağlandı.** Café'de ID sütunu yok. Klip içinde ID = satır sırası; klip
  sınırında Hungarian + IoU ≥ 0.5 ile bağlandı, eşleşmeyen kişi yeni ID aldı. Hızlı hareket eden
  kişide sınırda ID değişebilir (GT'de yapay ID switch).
- **Kameralar arası kimlik GT'si yok.** Multi-camera değerlendirmesi için ayrıca etiketlenmeli.
- **Aktivite etiketi klip bazlı.** Café grupları her klipte yeniden etiketliyor; aynı kişinin etiketi klip
  sınırında değişebilir (örn. TakingSelfie → Individual).
- **Oturma/kalkma etiketi yok.** Café'de bu bilgi bulunmuyor.
- GT kutuları anahtar karelerden üretildiği için kişiye tam oturmayabilir.
- `clip_map.csv`'deki zaman, kliplerin arka arkaya başladığı varsayımıyla hesaplandı (yaklaşık).

## Yeniden üretmek
```bash
python scripts/build_subset.py --zip "C:/Users/emira/OneDrive/Desktop/Cafe_Dataset.zip"
```
`--no-video` ile video atlanır. Sekanslar script başındaki `SEQUENCES` sözlüğünde.
