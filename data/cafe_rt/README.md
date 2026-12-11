# cafe_rt: Café test alt kümesi

`Cafe_Dataset.zip`'ten seçilmiş, ardışık kliplerden oluşan sekanslar. 5 FPS (29.97 / 6), 1920x1080; kare `i` aynı
sekanstaki bütün kameralarda aynı andır.

| Sekans | Mekân | Kameralar | GT | Not |
|---|---|---|---|---|
| E_s01, E_s02, E_s03 | E | 13–16 | var | 9 klip (~60 sn) |
| F_s01, F_s02, F_s03 | F | 5–8 | var | 9 klip (~60 sn); kalibrasyon yok |
| E_k01 – E_k04 | E | 15–16 | yok | 22 klip (~2,5 dk); kameralar E_s01'e göre dönmüş |

## Yapı

```
sequences/<seq>/
  clip_map.csv        sekans karesi -> orijinal klip, orijinal kare, zaman
  camXX/
    frames/           kareler (repoda yok; cafe/tools/rebuild_sequence.py ile üretilir)
    gt/gt.txt         MOT biçimi: frame,id,x,y,w,h,1,1,1 (piksel)
    gt/gt_fixed.txt   klip sınırında bölünen kişiler birleştirilmiş GT
    activity.csv      frame,id,group,class_id,class_name
    zones.json        masa, kasa, sıra, personel, ayna bölgeleri
```

Sınıflar: 1 Queueing, 2 Ordering, 3 Eating/Drinking, 4 Working/Studying, 5 Fighting, 6 TakingSelfie, 7 Individual.

## Bilinmesi gerekenler

- Café'de kişi kimliği sütunu yok: klip içinde kimlik satır sırasıdır, klip sınırında IoU ile bağlanmıştır; doğrulanan
  62 bölünme `gt_fixed.txt`'de birleştirilmiştir.
- Kameralar arası kimlik GT'si yoktur (E_s01'de 7 kişilik elle etiket: `tests/data/e_s01_identities.json`).
- Aktivite etiketi klip bazlıdır; oturma / kalkma etiketi yoktur.
