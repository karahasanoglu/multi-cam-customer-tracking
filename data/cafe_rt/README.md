# cafe_rt: Café test alt kümesi

`Cafe_Dataset.zip`'ten seçilmiş, ardışık kliplerden oluşan sekanslar. 5 FPS (29.97 / 6), 1920x1080; kare `i` aynı
sekanstaki bütün kameralarda aynı andır.

| Sekans | Mekân | Kameralar | GT | Not |
|---|---|---|---|---|
| D_s01, D_s02, D_s03 | D | 13–16 | var (`gt_fixed.txt`, `xcam_gt.json`) | 9 klip (~60 sn) |
| D_r01 – D_r05 | D | 13–16 | yok | ~2 dk kesitler (599 kare); etiketsiz QA ölçümü |
| B_s01, B_s02, B_s03 | B | 5–8 | var (`gt_fixed.txt`) | 9 klip (~60 sn); kalibrasyon yok |
| D_k01 – D_k04 | D | 15–16 | yok | 22 klip (~2,5 dk); kameralar D_s01'e göre dönmüş |

## Yapı

```
sequences/<seq>/
  clip_map.csv        frame,clip,orig_frame,camXX,... (örn. cam13,cam14,cam15,cam16; D_s/B_s/D_k)
  xcam_gt.json        kameralar arası kimlik eşleme GT'si (yalnız D_s01–D_s03)
  camXX/
    frames/           kareler (repoda yok; cafe/tools/rebuild_sequence.py ile üretilir)
    gt/gt.txt         MOT biçimi: frame,id,x,y,w,h,1,1,1 (piksel)
    gt/gt_fixed.txt   klip sınırında bölünen kişiler birleştirilmiş GT
    activity.csv      frame,id,group,class_id,class_name
```

Bölgeler (`zones.json`), kamera modelleri ve ortak masa numaraları veride değil, `scenes/<mekân>/<seq>/` altındadır.
`D_r01–D_r05` kesitleri `cafe/tools/make_clips.py` ile kamera başına mp4 olarak üretilir; repoda yalnız
`data/clips/<seq>/clip_map.csv` durur.

Sınıflar: 1 Queueing, 2 Ordering, 3 Eating/Drinking, 4 Working/Studying, 5 Fighting, 6 TakingSelfie, 7 Individual.

## Bilinmesi gerekenler

- Mekân harfleri Cafe_Dataset'teki kamera klasörlerinin sırasına göredir: A 1–4, B 5–8, C 9–12, D 13–16, E 17–20,
  F 21–24.
- Café'de kişi kimliği sütunu yok: klip içinde kimlik satır sırasıdır, klip sınırında IoU ile bağlanmıştır; doğrulanan
  62 bölünme `gt_fixed.txt`'de birleştirilmiştir.
- Kameralar arası kimlik GT'si (`xcam_gt.json`) yalnız `D_s01`, `D_s02` ve `D_s03` sekanslarında vardır; `D_r01–D_r05`, `D_k01–D_k04` ve `B_s01–B_s03`'te yoktur (`tests/data/d_s01_identities.json` ise `D_s01`'de kalibrasyon doğrulaması için 7 kişilik elle etikettir).
- Aktivite etiketi klip bazlıdır; oturma / kalkma etiketi yoktur.
