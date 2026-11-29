# Başlangıç sürümüne göre farklar

Karşılaştırma: `baseline-zip` dalı (`single_camera_tracking.zip`, kullanıcının verdiği başlangıç sürümü) ile çalışma klasörünün bugünkü hali (`temizlik` dalı: `main` üzerindeki ilk commit ve commit edilmemiş temizlik değişiklikleri). Büyük veri (kareler, videolar, outputs, indirilen ağırlıklar, kırpıntılar, .pkl) iki tarafta da karşılaştırma dışında.

Aynı farkları git ile görmek için:

```powershell
git diff baseline-zip --stat
```

```powershell
git diff baseline-zip -- src/common.py
```

## Özet

| | Sayı |
|---|---:|
| Yeni dosya | 33 |
| Değişen dosya | 10 |
| Silinen dosya | 0 |
| Eklenen satır | +5240 |
| Silinen satır | −218 |

## Yeni dosyalar

### (kök)

| Dosya | Satır | Ne işe yarar |
|---|---:|---|
| `.gitignore` | +23 | Git dışında kalanlar: kareler, videolar, outputs, indirilen ağırlıklar, kırpıntılar, .pkl, önbellekler. |

### configs

| Dosya | Satır | Ne işe yarar |
|---|---:|---|
| `configs/E_s01_cam15_cam16.json` | +201 | cam15–cam16 zemin homografisi kalibrasyon noktaları ve masa eşlemesi (iki kamera pilotu). |
| `configs/E_s01_cam15_cam16_epipolar.json` | +47 | cam15–cam16 epipolar uyum/kontrol noktaları ve masa üstü noktaları (oturan kişiler). |
| `configs/E_s01_plan.json` | +710 | Yaklaşık kroki (metre): her kameradan krokiye homografi noktaları. |
| `configs/E_s01_tables.json` | +5 | Dört kamerada yerel masa numarası → ortak masa numarası. |
| `configs/lens.json` | +14 | Lens bozulma katsayısı (k = -0,26). Çalışma kodu tarafından okunmuyor. |

### docs

| Dosya | Satır | Ne işe yarar |
|---|---:|---|
| `docs/homografi_plan.md` | +297 | Çok kameralı çalışmanın ana belgesi: pilot, epipolar, dört kamera, görünüşle ortak kimlik, kroki. |
| `docs/pipeline_duzeltmeleri.md` | +53 | Tek kamera pipeline düzeltmeleri ve doğrulamaları. |
| `docs/superpowers/plans/2026-11-29-dort-kamera-ortak-kimlik.md` | +256 | Dört kamera uygulama planı (kalibrasyon adımında durduruldu). |
| `docs/superpowers/specs/2026-11-29-dort-kamera-ortak-kimlik-design.md` | +155 | Dört kamera tasarım belgesi. |

### src

| Dosya | Satır | Ne işe yarar |
|---|---:|---|
| `src/epipolar.py` | +214 | Epipolar geometri, masa üstü homografisi, omuz düzlemi dönüşümü ve doğrulamaları. |
| `src/floor_plan.py` | +52 | Kamera → kroki (metre) homografisi; lens düzeltmesi sonrası izdüşüm. |
| `src/global_ids.py` | +155 | Görünüşe dayalı çevrimdışı iz kümeleme (vehicle_mtmc uyarlaması) ve kısıtlar: aynı kamera, hız, masa, kroki, galeri. |
| `src/global_tracking.py` | +278 | Kamera çifti gözlemleri (`observe`, `pair_score`) ve kare kare ortak kimlik (`MultiCamTracker`). |
| `src/lens.py` | +39 | Tek parametreli lens bozulma modeli (nokta ve görüntü düzeltme). |
| `src/pair_calibration.py` | +53 | Kamera çifti zemin kalibrasyonu ve doğrulaması. |
| `src/rig.py` | +67 | Kalibre kamera çifti geometrisi (`rig_from_pair`). |
| `src/run_global_ids.py` | +273 | Dört kamerada ortak kimlik giriş betiği (iz toplama, kümeleme, ızgara video, CSV). |
| `src/run_multicam.py` | +150 | İki kameralı (cam15–16) geometrik ortak kimlik pilotu; video yardımcıları. |
| `src/runtime_io.py` | +95 | Kaynak okuma (veri seti/video), CSV, run.json, geçici klasörde yazıp yayımlama. |

### tests

| Dosya | Satır | Ne işe yarar |
|---|---:|---|
| `tests/data/e_s01_identities.json` | +172 | Kameralar arası elle doğrulanmış 7 kişi (ölçüm etiketi). |
| `tests/test_epipolar_calibration.py` | +128 | Epipolar, masa üstü ve pilot kalibrasyon dosyası testleri. |
| `tests/test_floor_plan.py` | +63 | Kroki homografisi testleri. |
| `tests/test_global_ids.py` | +151 | İz kümeleme kısıtları ve galeri testleri. |
| `tests/test_lens.py` | +44 | Lens modeli testleri. |
| `tests/test_multicam.py` | +226 | Çift ve dört kamera kimlik ataması, ızgara düzeni testleri. |
| `tests/test_rig.py` | +29 | Pilot çift geometrisi testi. |
| `tests/test_runtime.py` | +185 | Tek kamera çalışma zamanı testleri (kaynak, bölge, çıktı, kimlik birleşmesi). |

### tools

| Dosya | Satır | Ne işe yarar |
|---|---:|---|
| `tools/build_plan.py` | +118 | Yaklaşık kroki dosyasını üretir. |
| `tools/calib_assist.py` | +186 | Kalibrasyon yardımcıları: arka plan, SIFT, kırpıntı, lens tahmini, kroki mozaiği. |
| `tools/compare_reid.py` | +161 | BoxMOT ReID modellerini etiketli kişilerde AUC ile karşılaştırır, iz vektörlerini kaydeder. |
| `tools/eval_global_ids.py` | +55 | Ortak kimlik çıktısını etiketli kişilere göre ölçer. |
| `tools/homography_tool.py` | +203 | Kamera çifti için etkileşimli zemin/epipolar nokta seçme aracı. |

## Silinen dosyalar

Yok. Başlangıç sürümündeki her dosya bugün de duruyor. Silinen içerik yalnız değişen dosyaların içinde (aşağıdaki diff'lerde `-` satırları).

## Değişen dosyalar

| Dosya | Eklenen | Silinen |
|---|---:|---:|
| `README.md` | +18 | −5 |
| `requirements.txt` | +2 | −1 |
| `src/common.py` | +123 | −99 |
| `src/lstm_posture.py` | +77 | −36 |
| `src/reid.py` | +45 | −13 |
| `src/run_pose_lstm_tracking.py` | +14 | −13 |
| `src/run_pose_tracking_lstm.py` | +13 | −13 |
| `src/zones.py` | +59 | −24 |
| `tools/zone_tool.html` | +16 | −7 |
| `tools/zone_tool.py` | +15 | −7 |

### `README.md` (+18 / −5)

- Personel kuralı metni yenilendi (rol alan dışında korunur).
- Yeni bölüm: "İki kamerada ortak kimlik" (run_multicam komutu).
- "Sonuçlar" başlığı "Önceki sürümün sonuçları" oldu; tablo güncellenmedi.
- Pipeline düzeltmeleri belgesine bağlantı; `--zones` ve `--debug-decisions` kullanım satırı.
- CSV sütunlarına `source_frame`, `source_time_sec` eklendi.
- Eksik: dört kameralı `run_global_ids.py` akışı README'de anlatılmıyor.

<details><summary>Tam diff</summary>

````diff
diff --git a/README.md b/README.md
index c9029c7..ee7a23d 100644
--- a/README.md
+++ b/README.md
@@ -37,10 +37,20 @@ kare üst üste gelirse değişir. Kasaya değen ve bacakları görünmeyen kiş
   oturduğu yerden kutu yüksekliğinin yarısı kadar uzaklaşması, kafasının kutu yüksekliğinin 0.12 katı kadar
   yükselmesi ya da kutu merkezinin 1 saniye boyunca hiçbir masaya yakın olmaması gerekir.
 - Masa doluluğu: masada en az bir kişi oturuyorsa masa doludur; son kişi gittikten sonra 3 saniye daha dolu sayılır.
-- Personel: personel alanında ya da kasa arkasında, görüldüğü karelerin en az %80'inde ve en az 10 karede bulunan
-  kişidir. Personel masa doluluğuna sayılmaz.
+- Personel rolü, alan içinde en az 10 gözlem ve toplamda en az %80 oran sağlandığında kazanılır. Aynı kimlik bu rolü alan dışında da korur. Personel masa sayımına girmez.
 
-## Sonuçlar
+## İki kamerada ortak kimlik
+
+E_s01 pilotu, cam15 ve cam16 görüntülerinde doğrulanan kişilere aynı global ID'yi verir.
+Yan yana video ve kişi kayıtları `outputs/multicam/E_s01_cam15_cam16/` altında üretilir.
+
+```powershell
+python src/run_multicam.py --seq E_s01 --cams 15 16 --calibration configs/E_s01_cam15_cam16.json
+```
+
+Pilot, ayaktaki kişiler için zemin homografisini, masada oturanlar için üst gövde noktaları ve görünüş benzerliğini kullanır. Ortak ID videoda `G` etiketiyle, `tracks.csv` içinde `global_id` sütununda görünür. Kalibrasyon aracı, bölge eşlemeleri ve görsel kontrol sonuçları [iki kamera pilot belgesinde](docs/homografi_plan.md) açıklanmıştır.
+
+## Önceki sürümün sonuçları
 
 Tracking, düzeltilmiş GT (`gt_fixed.txt`) ile CLEAR MOT (IoU 0.5) ve IDF1 metrikleriyle ölçülmüştür.
 
@@ -77,12 +87,15 @@ boxmot bağımlılıklarıyla kurulursa opencv sürümünü düşürür; bu nede
 bağımlılıkları `requirements.txt` içinde listelenmiştir. Pipeline boxmot'un iç `_track_detections` fonksiyonunu
 kullandığı için sürüm sabittir.
 
+Çalışma zamanı değişiklikleri, çıktı biçimleri ve doğrulama sonuçları [pipeline düzeltmeleri](docs/pipeline_duzeltmeleri.md) belgesindedir.
+
 ## Kullanım
 
 ```
 python src/run_pose_tracking_lstm.py --seq E_s01 --cam 13
 python src/run_pose_lstm_tracking.py --seq E_s01 --cam 13
 python src/run_pose_tracking_lstm.py --video kayit.mp4
+python src/run_pose_tracking_lstm.py --video kayit.mp4 --zones kamera.json --debug-decisions
 ```
 
 Seçenekler: `--seq`, `--cam` (veri setinden sekans ve kamera), `--video` (dosyadan; ~5 fps'e seyreltilir),
@@ -93,8 +106,8 @@ Seçenekler: `--seq`, `--cam` (veri setinden sekans ve kamera), `--video` (dosya
 | Dosya | İçerik |
 |---|---|
 | `tracked.mp4` | Kişiler kimlik ve durumuyla, masalar doluluk rengiyle çizilmiş video |
-| `tracks.csv` | `frame, id, x1, y1, x2, y2, score, posture, state, table` |
-| `tables.csv` | `frame, table, occupied, seated` |
+| `tracks.csv` | `frame, id, x1, y1, x2, y2, score, posture, state, table, source_frame, source_time_sec` |
+| `tables.csv` | `frame, table, occupied, seated, source_frame, source_time_sec` |
 
 Tracking değerlendirmesi:
````

</details>

### `requirements.txt` (+2 / −1)

- `boxmot==26.0.0` satırı çıkarıldı (README'deki ayrı `--no-deps` adımıyla kuruluyor).
- `rich` ve `PyYAML` eklendi.

<details><summary>Tam diff</summary>

````diff
diff --git a/requirements.txt b/requirements.txt
index 8ee3569..ee85fb9 100644
--- a/requirements.txt
+++ b/requirements.txt
@@ -6,10 +6,11 @@ opencv-python>=4.10
 numpy>=2.0
 scipy>=1.14
 pillow>=11.0
-boxmot==26.0.0  # Deep OC-SORT ve OSNet; --no-deps ile kur (opencv sürümünü düşürmesin), eksikler aşağıda
 filterpy
 lapcpp
 pandas<3
 pyarrow<24
 scikit-learn
 gdown<6
+rich
+PyYAML
````

</details>

### `src/common.py` (+123 / −99)

- Ayna filtresi takipten önce (`detect` içinde) uygulanıyor.
- `Tracker`: Relinker'a `max_age`; BoxMOT tespit indeksi doğrulaması.
- `Scene`: Relinker birleşmelerini uygulayan `remap`; personel sayımı ilk gözlemden; masa yeniden kontrolü; masa ID sözlüğü.
- `run`: `runtime_io` ile geçici klasöre kare kare CSV, `run.json`, `inference_fps`/`end_to_end_fps`, `--zones`, `--debug-decisions`.
- `open_source` ve kaynak okuma `runtime_io.py`'ye taşındı.

<details><summary>Tam diff</summary>

````diff
diff --git a/src/common.py b/src/common.py
index 2e8750e..3b9ca55 100644
--- a/src/common.py
+++ b/src/common.py
@@ -1,5 +1,6 @@
 import argparse
-import csv
+import itertools
+from contextlib import ExitStack
 import time
 from collections import Counter, defaultdict
 from pathlib import Path
@@ -15,6 +16,7 @@ import config
 import zones
 from draw import draw_info, draw_person
 from reid import Relinker
+from runtime_io import open_csv, open_source, publish, staging_directory, write_metadata
 
 
 def parse_args():
@@ -22,46 +24,20 @@ def parse_args():
     parser.add_argument("--seq", default="F_s01")
     parser.add_argument("--cam", type=int, default=5)
     parser.add_argument("--video", help="veri seti yerine bir video dosyası işle")
+    parser.add_argument("--zones", type=Path, help="video için bölge JSON dosyası")
+    parser.add_argument("--debug-decisions", action="store_true", help="karar ayrıntılarını decisions.csv dosyasına yaz")
     parser.add_argument("--imgsz", type=int, default=config.IMGSZ)
     parser.add_argument("--show", action="store_true", help="işlenen kareleri pencerede göster")
     return parser.parse_args()
 
 
-def open_source(args):
-    """Dönüş: (isim, kare sayısı, kare üreteci, işlenen fps). Video, LSTM'in eğitildiği config.FPS'e seyreltilir."""
-    if args.video:
-        cap = cv2.VideoCapture(args.video)
-        if not cap.isOpened():
-            raise SystemExit(f"Video açılamadı: {args.video}")
-        stride = max(1, round(cap.get(cv2.CAP_PROP_FPS) / config.FPS))
-        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // stride
-
-        def frames():
-            i = 0
-            while True:
-                ok, frame = cap.read()
-                if not ok:
-                    break
-                if i % stride == 0:
-                    yield frame
-                i += 1
-            cap.release()
-
-        return Path(args.video).stem, n_frames, frames(), cap.get(cv2.CAP_PROP_FPS) / stride
-
-    name = f"{args.seq}_cam{args.cam:02d}"
-    paths = sorted((config.DATA_DIR / args.seq / f"cam{args.cam:02d}" / "frames").glob("*.jpg"))
-    if not paths:
-        raise SystemExit(f"Kare bulunamadı: {name}")
-    return name, len(paths), (cv2.imread(str(p)) for p in paths), config.FPS
-
-
-def detect(model, frame, imgsz, device):
+def detect(model, frame, imgsz, device, areas):
     """Dönüş: (N, 6) kutu, skor, sınıf ve (N, 17, 3) keypoint."""
     result = model.predict(frame, conf=config.POSE_CONF, imgsz=imgsz, device=device, verbose=False)[0]
     dets = result.boxes.data.cpu().numpy().astype(np.float32).reshape(-1, 6)
     kpts = result.keypoints.data.cpu().numpy() if len(dets) else np.zeros((0, 17, 3), np.float32)
-    return dets, kpts
+    keep = np.array([not zones.in_mirror(areas, b[:4]) for b in dets], dtype=bool)
+    return dets[keep], kpts[keep]
 
 
 class Tracker:
@@ -72,7 +48,7 @@ class Tracker:
         tracker_cfg = dict(cfg["tracker"])
         tracker_cfg["max_age"] = max(1, round(tracker_cfg.pop("max_age_sec") * fps))
         self.tracker = DeepOcSort(DeepOcSortConfig(**tracker_cfg))
-        self.relink = Relinker(fps, **cfg["relink"])
+        self.relink = Relinker(fps, max_age=tracker_cfg["max_age"], **cfg["relink"])
         self.idx = 0
 
     def __call__(self, frame, dets, embs):
@@ -81,6 +57,8 @@ class Tracker:
         # boxmot==26.0.0 iç fonksiyonu: hazır ReID vektörlerini doğrudan vermenin tek yolu
         tracks = np.asarray(self.tracker._track_detections(dets, frame, embs=embs)).reshape(-1, 8)
         det_idx = tracks[:, 7].astype(int).tolist()
+        if any(d < 0 or d >= len(dets) for d in det_idx):
+            raise ValueError("BoxMOT geçersiz tespit indeksi döndürdü")
         ids = self.relink(self.idx, [(int(t[4]), t[:4].astype(float), embs[d]) for t, d in zip(tracks, det_idx)])
         return tracks[:, :4].astype(float), tracks[:, 5], det_idx, ids
 
@@ -98,77 +76,123 @@ class Scene:
         self.min_frames = max(1, round(config.MIN_TRACK_SEC * fps))
         leave_frames = max(1, round(config.TABLE_LEAVE_SEC * fps))
         self.tables = defaultdict(lambda: zones.TableState(leave_frames))
-        self.occupancy = zones.TableOccupancy(len(areas.get("table", [])), max(1, round(config.TABLE_EMPTY_SEC * fps)))
+        self.occupancy = zones.TableOccupancy(areas.get("table", {}), max(1, round(config.TABLE_EMPTY_SEC * fps)))
         self.seen, self.in_staff = Counter(), Counter()
-        self.rows, self.table_rows = [], []
-
-    def update(self, idx, boxes, ids, scores, kpts, postures):
+        self.staff, self.last = set(), {}
+
+    def remap(self, merges, expired):
+        for old, new in merges.items():
+            self.seen[new] += self.seen[old]
+            self.in_staff[new] += self.in_staff[old]
+            if old in self.staff:
+                self.staff.add(new)
+            if old in self.tables and (new not in self.tables or self.tables[old].table is not None):
+                self.tables[new] = self.tables[old]
+        for tid in set(merges) | expired:
+            self.staff.discard(tid)
+            for states in (self.seen, self.in_staff, self.tables, self.last):
+                states.pop(tid, None)
+
+    def update(self, idx, boxes, ids, scores, kpts, decisions, merges, expired, tracks, debug, source):
+        self.remap(merges, expired)
         people = []
-        for box, track_id, score, kp, posture in zip(boxes, ids, scores, kpts, postures):
-            table = self.tables[track_id](self.areas, box, kp, posture)
-            self.seen[track_id] += 1
-            if self.seen[track_id] < self.min_frames:
-                continue
-            staff_now = zones.is_staff(self.areas, box)
-            self.in_staff[track_id] += staff_now
-            staff = (staff_now and self.seen[track_id] >= config.STAFF_MIN_FRAMES
-                     and self.in_staff[track_id] / self.seen[track_id] >= config.STAFF_MIN_RATIO)
-            table = None if staff else table
-            state = "Personel" if staff else ("At table" if table else posture)
-            people.append((box, track_id, state, kp, table))
-            self.rows.append([idx, track_id, *(round(float(v), 1) for v in box), round(float(score), 3), posture, state,
-                              table or ""])
-        occupancy = self.occupancy([table for *_, table in people if table])
-        self.table_rows += [[idx, t + 1, int(full), n] for t, (full, n) in enumerate(occupancy)]
-        return people, occupancy
-
-    def save(self, out_dir):
-        with open(out_dir / "tracks.csv", "w", newline="") as f:
-            writer = csv.writer(f)
-            writer.writerow(["frame", "id", "x1", "y1", "x2", "y2", "score", "posture", "state", "table"])
-            writer.writerows(self.rows)
-        with open(out_dir / "tables.csv", "w", newline="") as f:
-            writer = csv.writer(f)
-            writer.writerow(["frame", "table", "occupied", "seated"])
-            writer.writerows(self.table_rows)
+        for box, tid, score, kp, decision in zip(boxes, ids, scores, kpts, decisions):
+            raw, confidence, override, posture = decision
+            self.seen[tid] += 1
+            self.in_staff[tid] += zones.is_staff(self.areas, box)
+            if (self.in_staff[tid] >= config.STAFF_MIN_FRAMES
+                    and self.in_staff[tid] >= self.seen[tid] * config.STAFF_MIN_RATIO):
+                self.staff.add(tid)
+            recheck = tid in merges.values() or idx - self.last.get(tid, idx) > 1
+            self.last[tid] = idx
+            table = None if tid in self.staff else self.tables[tid](self.areas, box, kp, posture, recheck)
+            state = "Personel" if tid in self.staff else ("At table" if table else posture)
+            if debug:
+                distance = zones.table_dist(self.areas["table"][table], zones.center(box)) if table else ""
+                debug.writerow([idx, tid, raw, confidence, int(override), posture, state, table or "", distance, *source])
+            if self.seen[tid] >= self.min_frames:
+                people.append((box, tid, state, kp, table))
+                if tracks is None:
+                    continue
+                tracks.writerow([idx, tid, *(round(float(v), 1) for v in box), round(float(score), 3),
+                                 posture, state, table or "", *source])
+        return people, self.occupancy([table for *_, table in people if table])
 
 
 def run(pipeline, make_step):
-    """Kaynağı kare kare işler. make_step(device, fps, areas, imgsz) bir kare için (kutular, ID'ler, skorlar,
-    keypoint'ler, duruşlar) döndüren fonksiyon üretir; aynadaki yansımalar bu fonksiyonda atılmış olmalı."""
     args = parse_args()
-    name, n_frames, frames, fps = open_source(args)
-    if args.imgsz != config.IMGSZ:
-        name += f"_{args.imgsz}"
-    out_dir = config.OUT_DIR / pipeline / name
-    out_dir.mkdir(parents=True, exist_ok=True)
     device = 0 if torch.cuda.is_available() else "cpu"
-    print(f"{name}: {n_frames} kare ({fps:.1f} fps), cihaz: {'GPU' if device == 0 else 'CPU'}")
-
-    areas = {} if args.video else zones.load(config.DATA_DIR / args.seq / f"cam{args.cam:02d}")
-    step = make_step(device, fps, areas, args.imgsz)
-    scene = Scene(areas, fps)
-    writer, times = None, []
-    for idx, frame in enumerate(frames, 1):
-        if writer is None:
-            height, width = frame.shape[:2]
-            writer = cv2.VideoWriter(str(out_dir / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
+    with open_source(args) as (name, count, fps, frames):
         start = time.perf_counter()
-        people, occupancy = scene.update(idx, *step(frame))
-        times.append(time.perf_counter() - start)
-
-        zones.draw(frame, areas, occupancy)
-        for box, track_id, state, kp, table in people:
-            draw_person(frame, box, track_id, state, kp, table)
-        draw_info(frame, idx, n_frames, 1.0 / max(times[-1], 1e-6))
-        writer.write(frame)
-        if args.show:
-            cv2.imshow(name, cv2.resize(frame, (width // 2, height // 2)))
-            if cv2.waitKey(1) & 0xFF == ord("q"):
-                break
-
-    writer.release()
-    cv2.destroyAllWindows()
-    scene.save(out_dir)
-    print(f"Track sayısı: {len({row[1] for row in scene.rows})}, ortalama hız: {len(times) / sum(times):.1f} FPS")
-    print(f"Çıktı: {out_dir}")
+        first = next(frames, None)
+        if first is None:
+            raise ValueError(f"Kaynakta okunabilir kare yok: {name}")
+        height, width = first[2].shape[:2]
+        size = (width, height)
+        zone_path = args.zones
+        if zone_path is None and not args.video:
+            candidate = config.DATA_DIR / args.seq / f"cam{args.cam:02d}" / "zones.json"
+            zone_path = candidate if candidate.exists() else None
+        areas = zones.load(zone_path, size)
+        step = make_step(device, fps, areas, args.imgsz)
+        scene = Scene(areas, fps)
+        target = config.OUT_DIR / pipeline / (name if args.imgsz == config.IMGSZ else f"{name}_{args.imgsz}")
+        folder = staging_directory(target)
+        metadata = dict(pipeline=pipeline, source=str(args.video or name), status="running", frames=0,
+                        fps=fps, image_size=size, device=str(device), imgsz=args.imgsz,
+                        zones=str(zone_path) if zone_path else None, debug_decisions=args.debug_decisions,
+                        models=[str(p) for p in (config.POSE_MODEL, config.REID_MODEL, config.POSTURE_LSTM_MODEL)],
+                        tracker=yaml.safe_load(config.DEEPOCSORT.read_text()),
+                        settings={k: v for k, v in vars(config).items() if k.isupper() and isinstance(v, (int, float))})
+        write_metadata(folder, metadata)
+        inference = 0.0
+        try:
+            with ExitStack() as stack:
+                if args.show:
+                    stack.callback(cv2.destroyAllWindows)
+                writer = cv2.VideoWriter(str(folder / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
+                stack.callback(writer.release)
+                if not writer.isOpened():
+                    raise ValueError(f"Video yazıcısı açılamadı: {folder}")
+                source_cols = ["source_frame", "source_time_sec"]
+                tracks = open_csv(stack, folder, "tracks.csv",
+                                  ["frame", "id", "x1", "y1", "x2", "y2", "score", "posture", "state", "table", *source_cols])
+                tables = open_csv(stack, folder, "tables.csv", ["frame", "table", "occupied", "seated", *source_cols])
+                debug = None
+                if args.debug_decisions:
+                    debug = open_csv(stack, folder, "decisions.csv",
+                                     ["frame", "id", "raw", "confidence", "counter_override", "posture", "state",
+                                      "table", "distance_px", *source_cols])
+                status = "complete"
+                for idx, (source_frame, timestamp, frame) in enumerate(itertools.chain([first], frames), 1):
+                    if frame.shape[:2] != (height, width):
+                        raise ValueError(f"Görüntü boyutu değişti: {name}, kare {source_frame}")
+                    source = (source_frame, round(timestamp, 6))
+                    before = time.perf_counter()
+                    result = step(idx, frame)
+                    elapsed = time.perf_counter() - before
+                    inference += elapsed
+                    people, occupancy = scene.update(idx, *result, tracks, debug, source)
+                    for table, (full, seated) in occupancy.items():
+                        tables.writerow([idx, table, int(full), seated, *source])
+                    zones.draw(frame, areas, occupancy)
+                    for person in people:
+                        draw_person(frame, *person)
+                    draw_info(frame, idx, count, 1 / max(elapsed, 1e-6))
+                    writer.write(frame)
+                    metadata["frames"] = idx
+                    if args.show:
+                        cv2.imshow(name, cv2.resize(frame, (max(1, width // 2), max(1, height // 2))))
+                        if cv2.waitKey(1) & 0xFF == ord("q"):
+                            status = "partial"
+                            break
+        except BaseException as exc:
+            metadata.update(status="failed", error=str(exc))
+            write_metadata(folder, metadata)
+            raise
+        n = metadata["frames"]
+        metadata.update(status=status, inference_fps=n / max(inference, 1e-6), end_to_end_fps=n / (time.perf_counter() - start))
+        write_metadata(folder, metadata)
+        output = publish(folder, target, status)
+        print(f"{n} kare, çıkarım {metadata['inference_fps']:.1f} FPS, uçtan uca {metadata['end_to_end_fps']:.1f} FPS")
+        print(f"Çıktı: {output}")
````

</details>

### `src/lstm_posture.py` (+77 / −36)

- Duruş girdisi 1080 referans yüksekliğine ölçekleniyor (`pose_features`).
- Kaçırılan karelerde hareket özellikleri sıfırlanıyor; uzun boşlukta geçmiş ve yumuşatıcı sıfırlanıyor.
- Aynı pencere uzunluğundakiler toplu çıkarım; Relinker birleşmesi için `remap`; karar ayrıntıları (ham, güven, kasa kuralı, son).

<details><summary>Tam diff</summary>

````diff
diff --git a/src/lstm_posture.py b/src/lstm_posture.py
index 3cf794e..bfb67c8 100644
--- a/src/lstm_posture.py
+++ b/src/lstm_posture.py
@@ -7,52 +7,93 @@ import torch
 import config
 
 sys.path.insert(0, str(config.ROOT / "posture_lstm"))
-from model import LABELS, WINDOW, Hysteresis, features, load_model
+from model import FRAME_H, LABELS, WINDOW, Hysteresis, features, load_model
 
 
-class TrackPosture:
-    """Tracking'den sonra: her track için son WINDOW kareyle karar verir, etiketi histerezisle değiştirir."""
+def pose_features(boxes, kpts, height):
+    scale = FRAME_H / height
+    points = np.array(kpts, dtype=np.float32, copy=True)
+    points[..., :2] *= scale
+    return features(np.asarray(boxes) * scale, points, np.ones(len(boxes), bool))
 
+
+class FramePosture:
     def __init__(self, device):
         self.device = "cuda" if device == 0 else "cpu"
         self.model = load_model(config.POSTURE_LSTM_MODEL, self.device)
-        self.history = defaultdict(lambda: deque(maxlen=WINDOW + 1))
         self.smoothers = defaultdict(Hysteresis)
+        self.last = {}
 
-    def __call__(self, ids, boxes, kpts, standing):
-        """standing[i] True ise o karede ham karar Standing'e çevrilir."""
-        out = []
-        for track_id, box, kp, force in zip(ids, boxes, kpts, standing):
-            hist = self.history[track_id]
-            hist.append((box, kp))
-            x = features(np.array([h[0] for h in hist]), np.array([h[1] for h in hist]), np.ones(len(hist), bool))
-            idx, conf = self.model.predict_last(torch.from_numpy(x[-WINDOW:])[None].to(self.device))
-            label, conf = LABELS[idx.item()], conf.item()
-            if force and label != "Standing":
-                label, conf = "Standing", 1.0
-            out.append(self.smoothers[track_id](label, conf))
-        return out
+    def remap(self, merges, expired):
+        for old, new in merges.items():
+            if self.last.get(old, -1) > self.last.get(new, -1):
+                self.last[new] = self.last[old]
+                self.smoothers[new] = self.smoothers[old]
+        for tid in set(merges) | expired:
+            self.smoothers.pop(tid, None)
+            self.last.pop(tid, None)
 
+    def predict(self, windows):
+        x = torch.from_numpy(np.stack(windows)).to(self.device)
+        idx, conf = self.model.predict_last(x)
+        return idx.cpu().numpy(), conf.cpu().numpy()
+
+    def classify(self, boxes, kpts, height):
+        if not len(boxes):
+            return np.empty(0, int), np.empty(0, np.float32)
+        return self.predict([pose_features(b[None], k[None], height) for b, k in zip(boxes, kpts)])
+
+    def smooth(self, frame, ids, indices, confidence, standing):
+        decisions = []
+        for tid, i, conf, force in zip(ids, indices, confidence, standing):
+            missing = frame - self.last.get(tid, frame - 1) - 1
+            if missing >= WINDOW:
+                self.smoothers.pop(tid, None)
+            elif missing:
+                self.smoothers[tid].run = 0
+            raw = LABELS[i]
+            override = bool(force and raw != "Standing")
+            final = self.smoothers[tid]("Standing" if override else raw, 1.0 if override else conf)
+            decisions.append((raw, float(conf), override, final))
+            self.last[tid] = frame
+        return decisions
 
-class FramePosture:
-    """Tracking'den önce: ID olmadığı için her tespit tek kareyle (pencere uzunluğu 1) sınıflandırılır. Etiket,
-    tracking'den sonra track başına histerezisle değiştirilir."""
 
+class TrackPosture(FramePosture):
     def __init__(self, device):
-        self.device = "cuda" if device == 0 else "cpu"
-        self.model = load_model(config.POSTURE_LSTM_MODEL, self.device)
-        self.smoothers = defaultdict(Hysteresis)
+        super().__init__(device)
+        self.history = defaultdict(lambda: deque(maxlen=WINDOW + 1))
+
+    def remap(self, merges, expired):
+        super().remap(merges, expired)
+        for old, new in merges.items():
+            history = self.history[new]
+            joined = sorted([*history, *self.history.pop(old, ())], key=lambda obs: obs[0])
+            history.clear()
+            for obs in joined:
+                if history and obs[0] - history[-1][0] > WINDOW:
+                    history.clear()
+                history.append(obs)
+        for tid in expired:
+            self.history.pop(tid, None)
 
-    def classify(self, boxes, kpts, standing):
-        """Dönüş: tespit başına (etiket indeksi, güven)."""
-        if len(boxes) == 0:
-            return np.zeros(0, int), np.zeros(0, np.float32)
-        x = np.stack([features(b[None], k[None], np.ones(1, bool))[0] for b, k in zip(boxes, kpts)])
-        idx, conf = self.model.predict_last(torch.from_numpy(x)[:, None].to(self.device))
-        idx, conf = idx.cpu().numpy(), conf.cpu().numpy()
-        force = np.asarray(standing, bool) & (idx != LABELS.index("Standing"))
-        idx[force], conf[force] = LABELS.index("Standing"), 1.0
-        return idx, conf
-
-    def smooth(self, ids, idx, conf):
-        return [self.smoothers[t](LABELS[i], c) for t, i, c in zip(ids, idx, conf)]
+    def classify_tracks(self, frame, ids, boxes, kpts, height):
+        groups = defaultdict(list)
+        for i, (tid, box, kp) in enumerate(zip(ids, boxes, kpts)):
+            history = self.history[tid]
+            if history and frame - history[-1][0] > WINDOW:
+                history.clear()
+            history.append((frame, box, kp))
+            frames, hist_boxes, points = zip(*history)
+            x = pose_features(hist_boxes, points, height)
+            # The three motion features describe consecutive observations only.
+            breaks = np.flatnonzero(np.diff(frames) != 1) + 1
+            x[breaks, -4:-1] = 0
+            window = x[-WINDOW:]
+            groups[len(window)].append((i, window))
+        indices = np.empty(len(ids), int)
+        confidence = np.empty(len(ids), np.float32)
+        for group in groups.values():
+            positions, windows = zip(*group)
+            indices[list(positions)], confidence[list(positions)] = self.predict(windows)
+        return indices, confidence
````

</details>

### `src/reid.py` (+45 / −13)

- OSNet ağırlıkları yüklenirken eksik/beklenmeyen anahtarlar reddediliyor.
- Relinker: birleşme ve zaman aşımı bildirimi (`merges`, `expired`), bellek temizliği, çakışmada belirgin öncelik kuralı, galeri uzunluk sınırı.

<details><summary>Tam diff</summary>

````diff
diff --git a/src/reid.py b/src/reid.py
index 10a4451..ace79c7 100644
--- a/src/reid.py
+++ b/src/reid.py
@@ -16,7 +16,10 @@ class ReID:
     def __init__(self, device):
         self.device = "cuda" if device == 0 else "cpu"
         model = build_backbone("osnet_x1_0", num_classes=1, pretrained=False, loss="triplet")
-        model.load_state_dict(torch.load(config.REID_MODEL, map_location="cpu"), strict=False)
+        keys = model.load_state_dict(torch.load(config.REID_MODEL, map_location="cpu"), strict=False)
+        invalid = [k for k in keys.missing_keys + keys.unexpected_keys if not k.startswith("classifier.")]
+        if invalid:
+            raise ValueError(f"OSNet ağırlıkları modelle uyuşmuyor: {invalid}")
         self.half = self.device == "cuda"
         self.model = model.to(self.device).eval()
         if self.half:
@@ -44,9 +47,12 @@ class Relinker:
     """Yeni track'i ilk `window` karesinde, son `gap_sec` içinde kaybolmuş ve yürüme mesafesindeki track'lerle
     görünüşe göre eşler; eşleşirse eski ID'yi verir."""
 
-    def __init__(self, fps, sim, gap_sec, speed, window, gallery):
+    def __init__(self, fps, sim, gap_sec, speed, window, gallery, max_age):
         self.fps, self.sim, self.speed, self.window, self.gallery = fps, sim, speed, window, gallery
         self.gap = round(gap_sec * fps)
+        self.keep = max(max_age, self.gap)
+        self.raw_last, self.recent = {}, {}
+        self.merges, self.expired = {}, set()
         self.mapping, self.gal, self.last, self.age = {}, defaultdict(list), {}, Counter()
         self.fresh, self.next_id = set(), 0
 
@@ -56,25 +62,47 @@ class Relinker:
 
     def __call__(self, idx, tracks):
         """tracks: [(tracker id, kutu, ReID vektörü)]. Dönüş: aynı sırayla çıktı ID'leri (1'den sıralı)."""
-        new = []
+        self.merges.clear()
+        self.expired.clear()
+        for rid, last in list(self.raw_last.items()):
+            if idx - last > self.keep + 1:
+                del self.raw_last[rid], self.mapping[rid], self.age[rid]
+                self.fresh.discard(rid)
+        for oid, (last, _) in list(self.last.items()):
+            if idx - last > self.keep + 1:
+                del self.last[oid], self.gal[oid]
+                self.expired.add(oid)
+        self.recent = {oid: f for oid, f in self.recent.items() if idx - f <= self.gap}
+        groups = defaultdict(list)
         for rid, box, emb in tracks:
-            self.age[rid] += 1
             if rid not in self.mapping:
                 self.mapping[rid] = self._new_id()
                 self.fresh.add(rid)
+            groups[self.mapping[rid]].append((rid, emb))
+        for oid, group in groups.items():
+            if len(group) < 2:
+                continue
+            gallery = np.mean(self.gal[oid], axis=0)
+            group.sort(key=lambda item: (self.raw_last.get(item[0], -1),
+                                         float(item[1] @ gallery), -item[0]), reverse=True)
+            for rid, _ in group[1:]:
+                self.mapping[rid] = self._new_id()
+                self.fresh.discard(rid)
+        new = []
+        for rid, box, emb in tracks:
+            self.age[rid] += 1
+            self.raw_last[rid] = idx
             if self.age[rid] <= self.window and rid in self.fresh:
                 new.append((rid, box, emb))
         active = {self.mapping[rid] for rid, _, _ in tracks}
-        cands = [o for o, (f, _) in self.last.items() if 0 < idx - f <= self.gap and o not in active]
+        cands = sorted(self.recent.keys() - active)
         if new and cands:
-            self._link(idx, new, cands)
-        out, seen = [], set()
+            self._link(idx, sorted(new, key=lambda item: item[0]), cands)
+        out = []
         for rid, box, emb in tracks:
             o = self.mapping[rid]
-            if o in seen:
-                self.mapping[rid] = o = self._new_id()
-            seen.add(o)
-            self.gal[o] = (self.gal[o] + [emb])[-100:]
+            self.gal[o] = (self.gal[o] + [emb])[-max(self.gallery, self.window):]
+            self.recent[o] = idx
             self.last[o] = (idx, box)
             out.append(o)
         return out
@@ -97,7 +125,11 @@ class Relinker:
             if np.isfinite(cost[i, j]):
                 rid, o = new[i][0], cands[j]
                 own = self.mapping[rid]
-                self.mapping[rid] = o
-                self.fresh.discard(rid)
+                self.merges[own] = o
+                self.recent.pop(own, None)
+                for alias in self.mapping:
+                    if self.mapping[alias] == own:
+                        self.mapping[alias] = o
+                        self.fresh.discard(alias)
                 self.gal[o] += self.gal.pop(own, [])
                 self.last.pop(own, None)
````

</details>

### `src/run_pose_lstm_tracking.py` (+14 / −13)

- `make_step` imzası `step(idx, frame)`; ayna filtresi `detect` içinde; karar tuple'ları ve birleşme/zaman aşımı geçişi.

<details><summary>Tam diff</summary>

````diff
diff --git a/src/run_pose_lstm_tracking.py b/src/run_pose_lstm_tracking.py
index 2d9b64d..adf46ec 100644
--- a/src/run_pose_lstm_tracking.py
+++ b/src/run_pose_lstm_tracking.py
@@ -1,9 +1,9 @@
+import numpy as np
 from ultralytics import YOLO
 
 import config
-import zones
 from common import Tracker, counter_standing, detect, run
-from lstm_posture import FramePosture
+from lstm_posture import FramePosture, LABELS
 from reid import ReID
 
 
@@ -13,17 +13,18 @@ def make_step(device, fps, areas, imgsz):
     tracker = Tracker(fps)
     posture = FramePosture(device)
 
-    def step(frame):
-        dets, kpts = detect(pose_model, frame, imgsz, device)
-        idx, conf = posture.classify(dets[:, :4], kpts, counter_standing(areas, dets[:, :4], kpts))
-        dets[:, 5] = idx
-        embs = reid(frame, dets)
-        boxes, scores, det_idx, ids = tracker(frame, dets, embs)
-        kpts, idx, conf = kpts[det_idx], idx[det_idx], conf[det_idx]
-        keep = [not zones.in_mirror(areas, b) for b in boxes]
-        boxes, scores, kpts, idx, conf = boxes[keep], scores[keep], kpts[keep], idx[keep], conf[keep]
-        ids = [i for i, k in zip(ids, keep) if k]
-        return boxes, ids, scores, kpts, posture.smooth(ids, idx, conf)
+    def step(idx, frame):
+        dets, kpts = detect(pose_model, frame, imgsz, device, areas)
+        standing = np.asarray(counter_standing(areas, dets[:, :4], kpts), bool)
+        labels, confidence = posture.classify(dets[:, :4], kpts, frame.shape[0])
+        dets[:, 5] = np.where(standing, LABELS.index("Standing"), labels)
+        boxes, scores, det_idx, ids = tracker(frame, dets, reid(frame, dets))
+        kpts = kpts[det_idx]
+        merges, expired = tracker.relink.merges, tracker.relink.expired
+        posture.remap(merges, expired)
+        labels, confidence, standing = labels[det_idx], confidence[det_idx], standing[det_idx]
+        decisions = posture.smooth(idx, ids, labels, confidence, standing)
+        return boxes, ids, scores, kpts, decisions, merges, expired
 
     return step
````

</details>

### `src/run_pose_tracking_lstm.py` (+13 / −13)

- `make_step(..., with_embeddings, models)`: çok kameralı akış için YOLO/OSNet paylaşımı ve ReID vektörü dönüşü.
- Toplu duruş sınıflandırması ve birleşme/zaman aşımı geçişi.

<details><summary>Tam diff</summary>

````diff
diff --git a/src/run_pose_tracking_lstm.py b/src/run_pose_tracking_lstm.py
index 317ccd2..e69a3fc 100644
--- a/src/run_pose_tracking_lstm.py
+++ b/src/run_pose_tracking_lstm.py
@@ -1,28 +1,28 @@
 from ultralytics import YOLO
 
 import config
-import zones
 from common import Tracker, counter_standing, detect, run
 from lstm_posture import TrackPosture
 from reid import ReID
 
 
-def make_step(device, fps, areas, imgsz):
-    pose_model = YOLO(str(config.POSE_MODEL))
-    reid = ReID(device)
+def make_step(device, fps, areas, imgsz, *, with_embeddings=False, models=None):
+    pose_model, reid = models if models is not None else (YOLO(str(config.POSE_MODEL)), ReID(device))
     tracker = Tracker(fps)
     posture = TrackPosture(device)
 
-    def step(frame):
-        dets, kpts = detect(pose_model, frame, imgsz, device)
-        embs = reid(frame, dets)
-        boxes, scores, det_idx, ids = tracker(frame, dets, embs)
+    def step(idx, frame):
+        dets, kpts = detect(pose_model, frame, imgsz, device, areas)
+        embeddings = reid(frame, dets)
+        boxes, scores, det_idx, ids = tracker(frame, dets, embeddings)
         kpts = kpts[det_idx]
-        keep = [not zones.in_mirror(areas, b) for b in boxes]
-        boxes, scores, kpts = boxes[keep], scores[keep], kpts[keep]
-        ids = [i for i, k in zip(ids, keep) if k]
-        postures = posture(ids, boxes, kpts, counter_standing(areas, boxes, kpts))
-        return boxes, ids, scores, kpts, postures
+        merges, expired = tracker.relink.merges, tracker.relink.expired
+        posture.remap(merges, expired)
+        labels, confidence = posture.classify_tracks(idx, ids, boxes, kpts, frame.shape[0])
+        standing = counter_standing(areas, boxes, kpts)
+        decisions = posture.smooth(idx, ids, labels, confidence, standing)
+        result = boxes, ids, scores, kpts, decisions, merges, expired
+        return (result, embeddings[det_idx]) if with_embeddings else result
 
     return step
````

</details>

### `src/zones.py` (+59 / −24)

- `validate`: görüntü boyutu, kalıcı masa ID'si (`id`, `next_table_id`), geçersiz tür ve çokgen denetimi.
- `load(path, size)`; masalar artık `{id: çokgen}` sözlüğü.
- `TableState(..., recheck)`: dönüşte/birleşmede masa yeniden kontrolü; `TableOccupancy` masa ID sözlüğüyle.

<details><summary>Tam diff</summary>

````diff
diff --git a/src/zones.py b/src/zones.py
index e5451a8..79166ce 100644
--- a/src/zones.py
+++ b/src/zones.py
@@ -6,14 +6,46 @@ import numpy as np
 import config
 
 
-def load(seq_dir):
-    """tools/zone_tool.py ile çizilen alanlar: tür -> [(N, 2) float32 dışbükey çokgen]. Dosya yoksa boş."""
-    path = seq_dir / "zones.json"
-    out = {}
-    if path.exists():
-        for z in json.loads(path.read_text())["zones"]:
-            out.setdefault(z["type"], []).append(cv2.convexHull(np.array(z["points"], np.float32)).reshape(-1, 2))
-    return out
+def validate(data, size=None, *, legacy=False, previous=()):
+    """Validate editor input and give legacy tables their original IDs."""
+    saved_size = data.get("image_size")
+    if saved_size is not None:
+        if (not isinstance(saved_size, list) or len(saved_size) != 2
+                or any(type(v) is not int or v <= 0 for v in saved_size)):
+            raise ValueError("Geçersiz bölge görüntü boyutu")
+        if size and tuple(saved_size) != tuple(size):
+            raise ValueError(f"Bölge boyutu {saved_size}, görüntü boyutu {size}")
+    ids = set()
+    ordinal = 0
+    for zone in data["zones"]:
+        kind = zone["type"]
+        pts = np.asarray(zone["points"], dtype=np.float32)
+        if kind not in config.ZONE_COLORS or pts.shape != (4, 2) or not np.isfinite(pts).all():
+            raise ValueError(f"Geçersiz bölge: {kind}")
+        unchanged = any(z["type"] == kind and z["points"] == zone["points"] for z in previous)
+        if cv2.contourArea(cv2.convexHull(pts)) <= 0 or not (legacy or unchanged or cv2.isContourConvex(pts)):
+            raise ValueError(f"{kind}: köşeleri sırayla girilmiş dışbükey dörtgen gerekli")
+        if kind == "table":
+            ordinal += 1
+            tid = zone.setdefault("id", ordinal)
+            if type(tid) is not int or tid <= 0 or tid in ids:
+                raise ValueError(f"Geçersiz veya yinelenen masa numarası: {tid}")
+            ids.add(tid)
+    return data
+
+
+def load(path, size):
+    areas = {}
+    if path is None:
+        return areas
+    data = validate(json.loads(path.read_text(encoding="utf-8")), size, legacy=True)
+    for zone in data["zones"]:
+        points = cv2.convexHull(np.array(zone["points"], dtype=np.float32)).reshape(-1, 2)
+        if zone["type"] == "table":
+            areas.setdefault("table", {})[zone["id"]] = points
+        else:
+            areas.setdefault(zone["type"], []).append(points)
+    return areas
 
 
 def box_poly(box):
@@ -81,9 +113,8 @@ def table_of(zones, box):
     if not tables:
         return None
     point = center(box)
-    dist = [table_dist(p, point) for p in tables]
-    best = int(np.argmin(dist))
-    return best + 1 if dist[best] <= config.TABLE_MAX_DIST * (box[3] - box[1]) else None
+    best = min(tables, key=lambda tid: table_dist(tables[tid], point))
+    return best if table_dist(tables[best], point) <= config.TABLE_MAX_DIST * (box[3] - box[1]) else None
 
 
 class TableState:
@@ -95,8 +126,11 @@ class TableState:
         self.leave_frames = leave_frames
         self.table, self.away, self.seat, self.head = None, 0, None, None
 
-    def __call__(self, zones, box, kpts, posture):
+    def __call__(self, zones, box, kpts, posture, recheck=False):
         foot, h, head = np.array([(box[0] + box[2]) / 2, box[3]]), box[3] - box[1], head_y(kpts)
+        if recheck and self.table is not None:
+            if table_dist(zones["table"][self.table], center(box)) > config.TABLE_MAX_DIST * h:
+                self.table, self.away = None, 0
         if self.table is None:
             if posture == "Sitting":
                 self.table = table_of(zones, box)
@@ -110,7 +144,7 @@ class TableState:
                   and self.head - head >= config.TABLE_LEAVE_RISE * self.seat[1])):
             self.table, self.away = None, 0
             return None
-        if table_dist(zones["table"][self.table - 1], center(box)) > config.TABLE_MAX_DIST * h:
+        if table_dist(zones["table"][self.table], center(box)) > config.TABLE_MAX_DIST * h:
             other = table_of(zones, box)
             if other is None:
                 self.away += 1
@@ -125,29 +159,30 @@ class TableState:
 class TableOccupancy:
     """Masada oturan biri varsa masa dolu; son kişi gittikten sonra empty_frames kare daha dolu sayılır."""
 
-    def __init__(self, n_tables, empty_frames):
+    def __init__(self, tables, empty_frames):
         self.empty_frames = empty_frames
-        self.since = [empty_frames] * n_tables
-        self.count = [0] * n_tables
+        self.since = dict.fromkeys(tables, empty_frames)
 
     def __call__(self, tables):
-        """tables: o karede masada oturanların masa numaraları. Dönüş: masa başına (dolu mu, oturan sayısı)."""
-        for t in range(len(self.since)):
-            self.count[t] = tables.count(t + 1)
-            self.since[t] = 0 if self.count[t] else self.since[t] + 1
-        return [(s < self.empty_frames, c) for s, c in zip(self.since, self.count)]
+        occupancy = {}
+        for tid, age in self.since.items():
+            count = tables.count(tid)
+            self.since[tid] = 0 if count else age + 1
+            occupancy[tid] = (self.since[tid] < self.empty_frames, count)
+        return occupancy
 
 
 def draw(img, zones, occupancy=None):
     for kind, polys in zones.items():
-        for i, p in enumerate(polys):
+        for i, p in (polys.items() if kind == "table" else enumerate(polys)):
             color = config.ZONE_COLORS[kind]
             if kind == "table" and occupancy:
                 color = config.TABLE_COLORS[occupancy[i][0]]
             cv2.polylines(img, [p.astype(np.int32)], True, color, 2, cv2.LINE_AA)
     if occupancy:
-        for i, (p, (full, n)) in enumerate(zip(zones["table"], occupancy)):
-            text = f"Masa {i + 1}: " + (f"dolu ({n})" if full else "bos")
+        for i, (full, n) in occupancy.items():
+            p = zones["table"][i]
+            text = f"Masa {i}: " + (f"dolu ({n})" if full else "bos")
             x, y = int(p[:, 0].mean()), int(p[:, 1].mean())
             (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
             cv2.rectangle(img, (x - w // 2 - 3, y - h - 3), (x + w // 2 + 3, y + 5), config.TABLE_COLORS[full], -1)
````

</details>

### `tools/zone_tool.html` (+16 / −7)

- Kalıcı masa ID'si, görüntü boyutu kaydı, yinelenen ID ve geçersiz dörtgen uyarıları.

<details><summary>Tam diff</summary>

````diff
diff --git a/tools/zone_tool.html b/tools/zone_tool.html
index cf8095a..fe63600 100644
--- a/tools/zone_tool.html
+++ b/tools/zone_tool.html
@@ -121,6 +121,7 @@ const T = Object.fromEntries(TYPES.map(t => [t.id, t]));
 const cv = document.getElementById("cv"), ctx = cv.getContext("2d"), main = document.getElementById("main");
 const $ = id => document.getElementById(id);
 
+let nextTableId = 1;
 let items = [], cur = -1, frame = 1, zones = [], done = false, draft = [], type = "table", sel = -1;
 let history = [], img = new Image(), view = {s: 1, x: 0, y: 0}, drag = null, saveTimer = null;
 
@@ -134,7 +135,13 @@ TYPES.forEach((t, i) => {
 });
 
 function chooseType(id) {
-  if (sel >= 0 && zones[sel].type !== id) { snapshot(); zones[sel].type = id; changed(); }
+  if (sel >= 0 && zones[sel].type !== id) {
+    snapshot();
+    zones[sel].type = id;
+    if (id === "table") zones[sel].id = nextTableId++;
+    else delete zones[sel].id;
+    changed();
+  }
   type = id;
   document.querySelectorAll(".type").forEach(b => b.classList.toggle("active", b.dataset.id === id));
   draw();
@@ -171,7 +178,9 @@ async function openItem(i) {
   cur = i;
   const it = items[i];
   const saved = await (await fetch(`/api/zones?seq=${it.seq}&cam=${it.cam}`)).json();
-  zones = saved.zones || []; done = !!saved.done; frame = saved.frame || it.clearest;
+  zones = saved.zones || [];
+  nextTableId = Math.max(saved.next_table_id || 1, ...zones.map(z => (z.id || 0) + 1));
+  done = !!saved.done; frame = saved.frame || it.clearest;
   draft = []; sel = -1; history = [];
   $("title").textContent = `${it.seq} · cam${String(it.cam).padStart(2, "0")}`;
   $("done").checked = done;
@@ -221,7 +230,7 @@ function draw() {
     pts.forEach(p => { ctx.beginPath(); ctx.arc(...p, i === sel ? 6 : 4, 0, 7); ctx.fillStyle = t.color; ctx.fill();
                        ctx.lineWidth = 1.5; ctx.strokeStyle = "#000"; ctx.stroke(); });
     const c = pts.reduce((a, p) => [a[0] + p[0] / 4, a[1] + p[1] / 4], [0, 0]);
-    label(`${t.name} ${counts[z.type]}`, c[0], c[1], t.color);
+    label(`${t.name} ${z.id ?? counts[z.type]}`, c[0], c[1], t.color);
   });
   if (draft.length) {
     const t = T[type], pts = draft.map(toScreen);
@@ -272,7 +281,7 @@ cv.addEventListener("mousedown", e => {
   draft.push(toImage(x, y));
   if (draft.length === 4) {
     snapshot();
-    zones.push({type, points: draft}); draft = []; sel = zones.length - 1;
+    zones.push(type === "table" ? {type, id: nextTableId++, points: draft} : {type, points: draft}); draft = []; sel = zones.length - 1;
     changed();
   }
   renderZones(); draw();
@@ -304,7 +313,7 @@ function renderZones() {
     counts[z.type] = (counts[z.type] || 0) + 1;
     const d = document.createElement("div");
     d.className = "zone" + (i === sel ? " sel" : "");
-    d.innerHTML = `<i style="background:${T[z.type].color}"></i><span>${T[z.type].name} ${counts[z.type]}</span>
+    d.innerHTML = `<i style="background:${T[z.type].color}"></i><span>${T[z.type].name} ${z.id ?? counts[z.type]}</span>
                    <button title="Sil">✕</button>`;
     d.onclick = () => { sel = i; renderZones(); draw(); };
     d.querySelector("button").onclick = ev => { ev.stopPropagation(); removeZone(i); };
@@ -328,8 +337,8 @@ async function save() {
   saveTimer = null;
   const it = items[cur];
   const res = await fetch(`/api/zones?seq=${it.seq}&cam=${it.cam}`,
-                          {method: "POST", body: JSON.stringify({frame, done, zones})});
-  setStatus(res.ok ? "Kaydedildi ✓" : "Kaydedilemedi!", res.ok);
+                          {method: "POST", body: JSON.stringify({frame, done, zones, next_table_id: nextTableId, image_size: [img.naturalWidth, img.naturalHeight]})});
+  setStatus(res.ok ? "Kaydedildi ✓" : (await res.json()).error || "Kaydedilemedi!", res.ok);
 }
 
 async function flushSave() { if (saveTimer) { clearTimeout(saveTimer); await save(); } }
````

</details>

### `tools/zone_tool.py` (+15 / −7)

- İlk kare önerisi yeni çıktı yolundan (`outputs/pose_tracking_lstm`); kayıt doğrulaması ve geçici dosyayla yazma.

<details><summary>Tam diff</summary>

````diff
diff --git a/tools/zone_tool.py b/tools/zone_tool.py
index 4d4686a..11b79b8 100644
--- a/tools/zone_tool.py
+++ b/tools/zone_tool.py
@@ -2,6 +2,8 @@ import argparse
 import csv
 import json
 import os
+import sys
+import tempfile
 import webbrowser
 from collections import Counter
 from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
@@ -9,6 +11,9 @@ from pathlib import Path
 from urllib.parse import parse_qs, urlparse
 
 ROOT = Path(__file__).resolve().parents[1]
+sys.path.insert(0, str(ROOT / "src"))
+from zones import validate
+
 SEQ_DIR = ROOT / "data" / "cafe_rt" / "sequences"
 OUT_DIR = ROOT / "outputs"
 PAGE = Path(__file__).with_name("zone_tool.html")
@@ -30,7 +35,7 @@ def cam_dirs():
 def clearest_frame(seq, cam, n_frames):
     """En az kişinin takip edildiği kare (outputs'taki tracks.csv'den); yoksa ilk kare. Pipeline track'leri birkaç kare
     sonra çizdiği için ilk kareler boş görünür, onlar atlanır."""
-    tracks = OUT_DIR / f"{seq}_cam{cam:02d}_botsort_lstm" / "tracks.csv"
+    tracks = OUT_DIR / "pose_tracking_lstm" / f"{seq}_cam{cam:02d}" / "tracks.csv"
     if not tracks.exists():
         return 1
     counts = Counter(int(r["frame"]) for r in csv.DictReader(open(tracks)))
@@ -40,7 +45,7 @@ def clearest_frame(seq, cam, n_frames):
 
 def load_zones(cam_dir):
     path = cam_dir / "zones.json"
-    return json.loads(path.read_text()) if path.exists() else {}
+    return validate(json.loads(path.read_text(encoding="utf-8")), legacy=True) if path.exists() else {}
 
 
 class Handler(BaseHTTPRequestHandler):
@@ -94,11 +99,14 @@ class Handler(BaseHTTPRequestHandler):
         d = self.target(url.query)
         if url.path != "/api/zones" or d is None:
             return self.send({"error": "bulunamadı"}, code=404)
-        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
-        zones = [{"type": z["type"], "points": [[round(x), round(y)] for x, y in z["points"]]}
-                 for z in data.get("zones", []) if len(z.get("points", [])) == 4]
-        (d / "zones.json").write_text(json.dumps({"frame": int(data.get("frame", 1)), "done": bool(data.get("done")),
-                                                  "zones": zones}, indent=1))
+        try:
+            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
+            validate(data, previous=load_zones(d).get("zones", []))
+            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=d, delete=False) as output:
+                json.dump(data, output, indent=1)
+            Path(output.name).replace(d / "zones.json")
+        except (KeyError, ValueError, TypeError, AttributeError) as exc:
+            return self.send({"error": str(exc)}, code=400)
         self.send({"ok": True})
````

</details>

## Belgeler

**Yeni belgeler:**

- `docs/homografi_plan.md` (+297 satır): Çok kameralı çalışmanın ana belgesi: pilot, epipolar, dört kamera, görünüşle ortak kimlik, kroki.
- `docs/pipeline_duzeltmeleri.md` (+53 satır): Tek kamera pipeline düzeltmeleri ve doğrulamaları.
- `docs/superpowers/plans/2026-11-29-dort-kamera-ortak-kimlik.md` (+256 satır): Dört kamera uygulama planı (kalibrasyon adımında durduruldu).
- `docs/superpowers/specs/2026-11-29-dort-kamera-ortak-kimlik-design.md` (+155 satır): Dört kamera tasarım belgesi.

**Ekleme yapılan belgeler:**

- `README.md`: "İki kamerada ortak kimlik" bölümü, pipeline düzeltmeleri bağlantısı, yeni kullanım satırı, yeni CSV sütunları.

**İçinden bir şey silinen belgeler:**

- `README.md`: Eski personel kuralı paragrafı (iki satır) tek satırlık yeni kuralla değişti; "## Sonuçlar" başlığı "## Önceki sürümün sonuçları" oldu; çıktı tablosundaki eski `tracks.csv` ve `tables.csv` sütun satırları yenileriyle değişti.
- `requirements.txt`: `boxmot==26.0.0` satırı.

**Değişmeyen belgeler:** `data/cafe_rt/README.md`.

## Değişmeyen önemli dosyalar

- `src/config.py`
- `src/draw.py`
- `tools/eval_mot.py`
- `posture_lstm/*`
- `posture_cls/*`
- `reid/*`
- `models/yolo26s_pose_ft.pt`
- `models/osnet_x1_0_cafe.pt`
- `data/cafe_rt (meta, gt, gt_fixed, zones.json, activity.csv)`
