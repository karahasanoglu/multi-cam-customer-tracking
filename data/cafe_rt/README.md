# cafe_rt: Café test alt kümesi

`Cafe_Dataset.zip`'ten seçilmiş, ardışık kliplerden oluşan sekanslar. 5 FPS (29.97 / 6), 1920x1080; kare `i` aynı
sekanstaki bütün kameralarda aynı andır.

| Sekans | Mekân | Kameralar | GT | Not |
|---|---|---|---|---|
| E_s01, E_s02, E_s03 | E | 13–16 | var (`gt_fixed.txt`, `xcam_gt.json`) | 9 klip (~60 sn) |
| E_r01 – E_r05 | E | 13–16 | yok | ~2 dk kesitler (599 kare); etiketsiz QA ölçümü |
| F_s01, F_s02, F_s03 | F | 5–8 | var (`gt_fixed.txt`) | 9 klip (~60 sn); kalibrasyon yok |
| E_k01 – E_k04 | E | 15–16 | yok | 22 klip (~2,5 dk); kameralar E_s01'e göre dönmüş |

**Dashboard kliplerinin kareleri burada değil**, `cafe/dashboard/clips/` altındadır; E_s02 ve E_s03'ün burada yalnız etiketleri vardır.
Bütün kesitlerin klip aralıkları: [README](../../README.md#mekânlar-kameralar-ve-klip-aralıkları).

## Yapı

```
sequences/<seq>/
  clip_map.csv        frame,clip,orig_frame,camXX,... (örn. cam13,cam14,cam15,cam16; E_s/F_s/E_k)
  xcam_gt.json        kameralar arası kimlik eşleme GT'si (yalnız E_s01–E_s03)
  camXX/
    frames/           kareler (repoda yok; cafe/tools/rebuild_sequence/ ile üretilir)
    gt/gt.txt         MOT biçimi: frame,id,x,y,w,h,1,1,1 (piksel)
    gt/gt_fixed.txt   klip sınırında bölünen kişiler birleştirilmiş GT
    activity.csv      frame,id,group,class_id,class_name
```

Bölgeler (`zones.json`), kamera modelleri ve ortak masa numaraları veride değil, `scenes/<mekân>/<seq>/` altındadır.
`E_r01–E_r05` kesitleri `cafe/tools/make_clips/` ile kamera başına mp4 olarak üretilir; repoda yalnız
`data/clips/<seq>/clip_map.csv` durur.

Sınıflar: 1 Queueing, 2 Ordering, 3 Eating/Drinking, 4 Working/Studying, 5 Fighting, 6 TakingSelfie, 7 Individual.

## Bilinmesi gerekenler

- Mekân harfleri makaledekilerle aynıdır: A 1–4, B 9–12, C 17–20, D 21–24, E 13–16, F 5–8.
- Café'de kişi kimliği sütunu yok: klip içinde kimlik satır sırasıdır, klip sınırında IoU ile bağlanmıştır; doğrulanan
  62 bölünme `gt_fixed.txt`'de birleştirilmiştir.
- Kameralar arası kimlik GT'si (`xcam_gt.json`) yalnız `E_s01`, `E_s02` ve `E_s03` sekanslarında vardır; `E_r01–E_r05`, `E_k01–E_k04` ve `F_s01–F_s03`'te yoktur (`tests/data/e_s01_identities.json` ise `E_s01`'de kalibrasyon doğrulaması için 7 kişilik elle etikettir).
- Aktivite etiketi klip bazlıdır; oturma / kalkma etiketi yoktur.
