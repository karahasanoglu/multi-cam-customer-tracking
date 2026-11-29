# Dört Kamerada Ortak Kimlik: Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** E_s01'in cam13–16 kameralarında aynı kişi videoda her kamerada aynı `G` kimliğiyle görünsün.

**Architecture:** Her kameranın zemini cam15 referansına bağlanır (`rig`). Herhangi iki kamera arasındaki zemin aktarımı referans üzerinden türetilir. Oturan kişiler için epipolar ve omuz düzlemi yalnız kalibre edilmiş çiftlerde kullanılır. `MultiCamTracker` çift çift puanlar, onaylı kenarları kimlik gruplarında birleştirir, bir kamerada bir `G`'yi yalnız bir kişiye verir. Mevcut iki kameralı akış aynı koddan, tek çiftli bir rig olarak geçer.

**Tech Stack:** Python 3.12, OpenCV, NumPy, SciPy (`linear_sum_assignment`), mevcut YOLO/OSNet/LSTM/boxmot 26.0.0 pipeline'ı, `unittest`.

**Spec:** `docs/superpowers/specs/2026-11-29-dort-kamera-ortak-kimlik-design.md`

> **Durum (29 Kasım 2026):** Görev 1–4 ve lens modeli tamamlandı. Görev 5 (cam13/cam14 kalibrasyonu) kullanıcı kararıyla durduruldu; Görev 6 yapılmadı. Bkz. `docs/homografi_plan.md`, "Dört kamera durumu".

## Global Constraints

- Çalıştırma ve test ortamı: `C:\Users\emrez\AppData\Local\Temp\cafe-multicam-1795896640577\Scripts\python.exe` (aşağıda `PY`). Sistem Python'unda boxmot yok.
- Proje bir git deposu değil. Commit adımı yoktur. Her görev sonunda tüm testler `PY -m unittest discover -s tests` ile geçmeli.
- Kalibrasyon doğrulama eşikleri değiştirilmez: zemin uyum ve kontrol hatası ≤ köşegenin %1'i (1920×1080'de 22,0 px), epipolar kontrol ≤ 12 px, masa üstü ≤ 12 px. Ayrıca `pair_calibration.calibrate` en az 6 uyum + 2 kontrol, `epipolar.calibrate_fundamental` en az 8 uyum + 2 kontrol, `epipolar.fit_tabletop` en az 4 çift ister.
- `global_tracking.SETTINGS` içindeki mevcut değerler değiştirilmez. Yeni ayar yalnız `merge_confirmation_frames = 6`.
- Yanlış birleşme, bölünmeden kötüdür. Emin olunamayan kişi gri kalır.
- Kalibrasyon noktalarını uygulayıcı seçer. Kullanıcı yalnız `outputs/calibration/` altındaki kontrol görüntülerine bakar.
- Mevcut iki kameralı komut çalışmaya devam eder: `PY src/run_multicam.py --seq E_s01 --cams 15 16 --calibration configs/E_s01_cam15_cam16.json`.

## Spec'ten sapma (kullanıcı onayı gerekir)

Spec "İki ayrı `G` hiçbir zaman birleştirilmez" diyor. Kamera yerleşiminde bu kural kalıcı bölünme üretir:
- cam13–cam14 bir uçtan, cam15–cam16 karşı uçtan bakıyor. Aynı kişi önce iki yarıda ayrı ayrı `G` alır, örneğin 13–14'te G5 ve 15–16'da G2.
- Sonra gelen çapraz kenar (14–15) bu iki `G`'yi asla birleştiremez.

Plan bu yüzden şu kuralla birleştirmeye izin verir:
- İki farklı `G` taşıyan çapraz kenar `merge_confirmation_frames = 6` ardışık karede doğrulanmalı.
- Birleşmiş grupta hiçbir kamerada aynı karede iki aktif yerel kimlik olmamalı.
- Koşullar sağlanırsa küçük numaralı `G` kalır, diğerinin bütün bağları ona taşınır. Geçmiş CSV satırları değişmez.

Onaylanırsa spec'in 5. bölümü buna göre güncellenir (Görev 6).

## Review Focus

1. **İki yarıda bağımsız oluşan iki `G`:** Aynı kişi iki gruba ayrılırsa çapraz kenar 6 karede onları tek `G`'de birleştirmeli. Test: Görev 2, `test_two_groups_merge_after_cross_edge`.
2. **Dolaylı bağlantıda aynı kamerada çakışma:** Bir birleşme bir kamerada iki aktif kişiyi aynı gruba sokacaksa reddedilmeli. Test: Görev 2, `test_merge_rejected_when_camera_conflict`.
3. **Kişi bir kamerada görünür, diğerinde hiç görünmez:** Tek kamerada kalan kişi `G` almamalı (gri). Test: Görev 2, `test_single_camera_person_stays_local`.
4. **Ters sırada yazılmış epipolar dosyası** (`cameras [16, 15]`): Rig yüklenirken açık bir hata vermeli, sessizce yanlış yönde kullanılmamalı. Test: Görev 1, `test_epipolar_order_must_match_pair`.
5. **Zincirleme zemin kalibrasyonu:** 13→14→15 bileşimi doğru sırada çarpılmalı, kopuk zincir reddedilmeli. Test: Görev 1, `test_chain_composes_and_rejects_gap`.

---

### Görev 1: Rig yapılandırması ve yükleyici

**Files:**
- Create: `src/rig.py`
- Test: `tests/test_rig.py`

**Interfaces:**
- Consumes: `pair_calibration.load_calibration(path, seq, cams, sizes) -> dict` (anahtarlar: `matrix` ikinci→ilk kamera, `overlap` [ilk zarf, ikinci zarf], `tables` [[ilk, ikinci], ...]). `epipolar.load_fundamental(path, seq, cams, sizes) -> F`. `epipolar.load_seated_matrix(path, ground_matrix_second_to_first, sizes) -> np.ndarray | None`.
- Produces:
  ```python
  @dataclass
  class PairGeometry:
      ground: np.ndarray                 # 3x3, ikinci kamera pikseli -> ilk kamera pikseli
      fundamental: np.ndarray | None     # x_second^T F x_first = 0
      seated_matrix: np.ndarray | None   # ilk -> ikinci omuz düzlemi

  @dataclass
  class Rig:
      sequence: str
      cameras: list[int]                          # CLI sırası
      reference: int
      to_reference: dict[int, np.ndarray]         # kamera pikseli -> referans pikseli; referans için birim matris
      hulls: dict[int, np.ndarray]                # kameranın kendi pikselinde kalibre zemin zarfı (N, 2) float32
      tables: dict[int, dict[int, int]]           # kamera -> {yerel masa: ortak masa}
      pairs: dict[tuple[int, int], PairGeometry]  # i < j, rig'deki her kamera çifti

  def load_rig(path: Path, seq: str, cams: list[int], sizes: dict[int, list[int]]) -> Rig
  def rig_from_pair(calibration: Path, epipolar: Path | None, seq: str, cams: list[int],
                    sizes: dict[int, list[int]]) -> Rig
  def ground_transfer(rig: Rig, src: int, dst: int) -> np.ndarray   # inv(to_reference[dst]) @ to_reference[src]
  ```

Rig JSON biçimi. Dosya yolları rig dosyasının klasörüne göredir.
```json
{"sequence": "E_s01", "reference": 15,
 "ground": {"16": ["E_s01_cam15_cam16.json"], "14": ["E_s01_cam15_cam14.json"],
            "13": ["E_s01_cam15_cam14.json", "E_s01_cam14_cam13.json"]},
 "epipolar": ["E_s01_cam15_cam16_epipolar.json", "E_s01_cam13_cam14_epipolar.json"],
 "tables": {"15": {"1": 1, "2": 2}, "16": {"1": 1, "3": 2}, "13": {"4": 2}, "14": {}}}
```

Kurallar:
- **Zemin zinciri:** Her `ground[c]` listesi referanstan kameraya doğru sıralıdır. İlk dosyanın `cameras[0]` değeri referans, son dosyanın `cameras[1]` değeri `c` olmalı. Ardışık dosyalarda `k.cameras[1] == k+1.cameras[0]` olmalı. Uymazsa `ValueError("zemin zinciri kopuk")`. Bileşim: `to_reference[c] = H_1 @ H_2 @ ... @ H_n`.
- **Zarflar:** `hulls[c]` zincirin son dosyasının `overlap[1]` değeridir. Referansın zarfı, referansı ilk kamera olarak içeren bütün dosyaların `overlap[0]` noktalarının dışbükey zarfıdır.
- **Çiftler:** `pairs[(i, j)]` için `ground = ground_transfer(rig, j, i)`. `cameras == [i, j]` olan bir epipolar dosyası varsa fundamental ve seated matris yüklenir; seated için `load_seated_matrix(path, ground, [sizes[i], sizes[j]])` çağrılır. Dosyanın `cameras` değeri `[j, i]` ise `ValueError("epipolar kamera sırası küçükten büyüğe olmalı")`.
- **`rig_from_pair`:** Bugünkü `run_multicam` davranışını üretir:
  - `to_reference = {cams[0]: I, cams[1]: matrix}`
  - `hulls = {cams[0]: overlap[0], cams[1]: overlap[1]}`
  - `tables[cams[i]] = {pair[i]: pair[0]}`
  - Epipolar yolu verilmemişse `<ad>_epipolar.json` yan dosyası aranır.

- [ ] **Adım 1: Başarısız testleri yaz** (`tests/test_rig.py`). Sentetik kalibrasyonlar geçici klasörde `pair_calibration.calibrate` ile üretilir.
  - `test_chain_composes_and_rejects_gap`: `cam15_cam14` dosyası 14→15 için (+10, 0), `cam14_cam13` dosyası 13→14 için (0, +5) öteleme verir. Beklenen: `project(to_reference[13], (100, 100)) ≈ (110, 105)`. Zincir `[cam15_cam14, cam15_cam16]` verilirse `"zemin zinciri kopuk"` hatası.
  - `test_ground_transfer_between_non_reference_cameras`: `project(ground_transfer(rig, 13, 14), (100, 100)) ≈ (100, 105)`.
  - `test_epipolar_order_must_match_pair`: `cameras [16, 15]` içeren epipolar dosyasıyla `load_rig` hata verir.
  - `test_rig_from_pair_matches_legacy`: `configs/E_s01_cam15_cam16.json` ile `rig_from_pair` sonucu:
    - `pairs[(15, 16)].ground` değeri `load_calibration(...)["matrix"]` ile aynı.
    - `tables[16] == {1: 1, 3: 2, 2: 3, 4: 4, 5: 5}`.
    - `seated_matrix is not None`.
- [ ] **Adım 2:** `PY -m unittest tests.test_rig -v` çalıştır. Beklenen: `ModuleNotFoundError: rig`.
- [ ] **Adım 3:** `src/rig.py` içinde yukarıdaki imzaları uygula.
- [ ] **Adım 4:** `PY -m unittest discover -s tests` çalıştır. Beklenen: hepsi OK.

### Görev 2: N kameralı kimlik ataması

**Files:**
- Modify: `src/global_tracking.py` (`SETTINGS`, yeni `MultiCamTracker`; `GlobalTracker` ince sarmalayıcıya dönüşür)
- Test: `tests/test_multicam.py` (mevcut testler değişmeden kalır, yenileri eklenir)

**Interfaces:**
- Consumes: `rig.PairGeometry`. `observe`, `pair_score` ve `Observation` aynen kalır. `run_multicam` artık `observe` fonksiyonuna `matrix=np.eye(3)` geçer; nokta kameranın kendi pikselinde kalır.
- Produces:
  ```python
  class MultiCamTracker:
      def __init__(self, cameras: list[int], pairs: dict[tuple[int, int], PairGeometry]): ...
      pending: dict[tuple[int, int, int, int], int]  # (cam_i, local_i, cam_j, local_j) -> ardışık kare
      bindings: dict[int, dict[int, int]]            # kamera -> {yerel id: G}
      next_id: int
      def remap(self, cam: int, merges: dict[int, int], expired: set[int]) -> None
      def update(self, groups: dict[int, list[Observation]]) -> dict[int, list[int | None]]
  class GlobalTracker:  # mevcut arayüz: __init__(fundamental=None, seated_matrix=None), update(left, right) -> [list, list],
                        # remap(side, merges, expired), bindings (iki sözlüklü liste), pending ((sol, sağ) anahtarlı), next_id
  ```
  `GlobalTracker`, `MultiCamTracker([0, 1], {(0, 1): PairGeometry(np.eye(3), fundamental, seated_matrix)})` üzerine kurulur.

Kare başına algoritma. Burası imzanın belirlemediği kısım:
1. `active[c]`: bu karede `c` kamerasında görünen yerel kimliklerin `G` kümesi.
2. Her `(i, j)` çifti ve her `(a, b)` adayı için:
   - Atla: `ga == gb != None`; ya da `ga` `active[j]` içinde ve `ga != gb`; ya da `gb` `active[i]` içinde ve `gb != ga`.
   - Puan: `b` gözleminin `point` değeri `inside` ise `project(pair.ground, b.point)` ile `i` pikseline taşınır (`dataclasses.replace`). Sonra `pair_score(a, b', pair.fundamental, pair.seated_matrix)` çağrılır.
3. Mevcut belirsizlik filtresi ve `linear_sum_assignment` çift başına aynen uygulanır.
4. `pending[(i, la, j, lb)]` sayacı artar. O karede eşleşmeyen anahtarlar silinir.
5. Uygulama:
   - **İki taraf da `G`'siz, sayaç ≥ `confirmation_frames`:** Yeni `G` verilir.
   - **Biri `G`'li, sayaç ≥ `confirmation_frames`:** `G` diğerine verilir. Aynı kamerada o `G`'yi taşıyan pasif eski yerel kimlik silinir (bugünkü devir davranışı).
   - **İki farklı `G`, sayaç ≥ `merge_confirmation_frames`:** İki grubun bu karede aynı kamerada aktif yerel kimliği yoksa küçük `G` kalır, büyüğün bütün bağları küçüğe taşınır. Çakışma varsa birleşme yapılmaz.
   - Her atamadan önce o `G`'nin aynı kamerada başka bir aktif yerel kimlikte olmadığı yeniden kontrol edilir. Aynı karede iki çift çakışırsa önce işlenen kazanır.

- [ ] **Adım 1: Başarısız testleri yaz** (kameralar 13–16, her çiftte `ground` birim matris; `obs` yardımcısı kullanılır; kutu yüksekliği 100 olduğu için mesafe eşiği 50):
  - `test_indirect_link_shares_id`: Kameralar 13, 14, 15. Ayak noktaları x = 50, 60, 105. 13–14 (10) ve 14–15 (45) aday olur, 13–15 (55) olmaz. 3 kare sonra üç kamerada aynı `G` beklenir.
  - `test_two_groups_merge_after_cross_edge`:
    - 1. evre, 3 kare: 13 ve 14 x=50'de, 15 ve 16 x=300'de. Sonuç: 13–14 bir `G` (G1), 15–16 başka bir `G` (G2).
    - 2. evre: 15 ve 16 x=70'e gelir. 5 kare boyunca `G`'ler farklı kalmalı.
    - 6. karede dört kamera da G1'i göstermeli.
  - `test_merge_rejected_when_camera_conflict`: G1 = 13:x–14:a ve G2 = 14:b–15:y gruplarını kur. Sonra 14:a ile 14:b aynı karede görünürken 13:x–15:y kenarını 8 kare sürdür. `G`'ler farklı kalmalı.
  - `test_single_camera_person_stays_local`: Yalnız 13'te görünen kişi 10 kare sonra `None` kalmalı.
  - `test_no_duplicate_gid_in_camera`: Rastgele 200 karelik sentetik akışta (`numpy` seed 0) hiçbir kare ve kamerada aynı `G` iki kez dönmemeli.
- [ ] **Adım 2:** `PY -m unittest tests.test_multicam -v` çalıştır. Beklenen: yeni testler FAIL (`MultiCamTracker` yok), eskiler OK.
- [ ] **Adım 3:** `SETTINGS["merge_confirmation_frames"] = 6` ekle. `MultiCamTracker` sınıfını uygula. `GlobalTracker` sınıfını sarmalayıcıya çevir.
- [ ] **Adım 4:** `PY -m unittest discover -s tests` çalıştır. Beklenen: hepsi OK, eski 7 multicam testi değişmeden.

### Görev 3: run_multicam'i N kameraya genişlet

**Files:**
- Modify: `src/run_multicam.py`
- Test: `tests/test_multicam.py` (`compose_panes` için)

**Interfaces:**
- Consumes: `rig.load_rig`, `rig.rig_from_pair`, `global_tracking.MultiCamTracker`, mevcut `make_step`, `Scene`, `runtime_io`.
- Produces:
  - CLI: `--cams` (`nargs="+"`, 2–4 kamera, değilse hata). `--rig PATH` ile `--calibration PATH` birbirini dışlar ve biri zorunlu. `--epipolar` yalnız `--calibration` ile kullanılır.
  - `compose_panes(panes: list[np.ndarray]) -> np.ndarray`: 2 pano yan yana; 3 ya da 4 pano 2×2 ızgara (eksik pano siyah).
  - Çıktı klasörü `outputs/multicam/<seq>_cam13_cam14_cam15_cam16/`. Video adı 2 kamerada `paired.mp4`, daha fazlasında `grid.mp4`.
  - CSV sütunları aynı kalır.
  - `status`: `G` varsa `confirmed`; yerel kimlik herhangi bir `pending` anahtarında geçiyorsa `pending`; değilse `local`.
  - `run.json` içinde rig yolu, kameralar ve çift listesi yer alır (her çift için `fundamental` var mı, `seated` var mı).

- [ ] **Adım 1:** `test_compose_panes_layouts` testini yaz. 540×960'lık 2 pano 540×1920 vermeli; 4 pano 1080×1920 vermeli; 3 panoda sağ alt çeyrek sıfır olmalı.
- [ ] **Adım 2:** Testi çalıştır. Beklenen: FAIL (`compose_panes` yok).
- [ ] **Adım 3:** `run_multicam.py` dosyasını rig, `MultiCamTracker` ve `compose_panes` ile yeniden düzenle.
  - Kamera başına `steps`, `scenes`, `areas` listeleri sözlüğe dönüşür.
  - `observe` çağrısında `table_maps` yerine `rig.tables[c]`, zarf olarak `rig.hulls[c]`, matris olarak `np.eye(3)` kullanılır.
- [ ] **Adım 4:** `PY -m unittest discover -s tests` çalıştır. Beklenen: hepsi OK.
- [ ] **Adım 5: İki kameralı eşdeğerlik.** Mevcut çıktıyı `outputs/multicam/E_s01_cam15_cam16/tracks.csv` olarak sakla. Sonra `PY src/run_multicam.py --seq E_s01 --cams 15 16 --calibration configs/E_s01_cam15_cam16.json` çalıştır. Beklenenler:
  - `run.json` `complete` döner.
  - Ön masa için cam15 yerel 4/6/9 ↔ cam16 yerel 9/7/6 üç ayrı `G` alır, ilk onay 3. kare civarında olur.
  - Yinelenen `G` yoktur.
  - Önceki CSV'den farklı satırlar yalnız `G` birleşmesiyle açıklanabilir. Farklar sayılıp raporlanır.

### Görev 4: Kalibrasyon yardımcı aracı

**Files:**
- Create: `tools/calib_assist.py`

**Interfaces:**
- Consumes: `rig.load_rig`, `rig.ground_transfer`, `pair_calibration.project`.
- Produces (alt komutlar; çıktılar `outputs/calibration/` altında):
  - `background --seq E_s01 --cams 13 14 15 16`: Her 10. karenin medyanı alınır, `camXX_bg.png` yazılır.
  - `sift --seq E_s01 --cams A B --out FILE`: İki arka planda SIFT eşleştirmesi yapılır. Oran testi 0,75, sonra `cv2.findFundamentalMat(..., cv2.USAC_MAGSAC, 3.0)` ile inlier'lar bulunur. Görüntüyü 8×6 ızgaraya bölüp her hücreden en fazla 2 inlier alınır. Sonuç `{"candidates": [[[xA, yA], [xB, yB]], ...]}` biçiminde yazılır.
  - `crops --seq E_s01 --cams A B --file JSON --key fit|check|tabletop`: Her çift için iki kameradan 180×180 kırpıntı yan yana konur, ×2 büyütülür, noktaya artı işareti çizilir. Sonuç `<dosya>_<key>.jpg`.
  - `grid --rig configs/E_s01_rig.json`: Referans zarfı içinde 40 px aralıklı ızgara `inv(to_reference[c])` ile her kameraya taşınır ve çizilir. Sonuç `grid_camXX.jpg` ve 2×2 özet `grid_all.jpg`.
- [ ] **Adım 1:** Aracı yaz.
- [ ] **Adım 2:** `PY tools/calib_assist.py background --seq E_s01 --cams 13 14 15 16` çalıştır. Beklenen: dört PNG yazılır, açıldığında insanlar büyük ölçüde silinmiş görünür.
- [ ] **Adım 3:** Mevcut pilot için tek çiftli geçici bir rig ile `grid` komutunu çalıştır. Beklenen: cam16'da ızgara zemine oturur ve ön masa çevresinde kayma 22 px'ten az görünür.

### Görev 5: E_s01 dört kamera kalibrasyonu

**Files:**
- Create:
  - Zemin: `configs/E_s01_cam15_cam14.json`, `configs/E_s01_cam15_cam13.json`. Doğrudan bağlantı tutmazsa `configs/E_s01_cam14_cam13.json` ile zincir kurulur.
  - Epipolar: oturanları paylaşan her çift için `configs/E_s01_camI_camJ_epipolar.json` (I < J).
  - Rig: `configs/E_s01_rig.json`.
- Modify: `tests/test_epipolar_calibration.py`. `test_pilot_calibration_files_load` testinin yanına `test_e_s01_rig_loads` eklenir: rig yüklenmeli, her epipolar çiftinde `fundamental is not None` olmalı.

**Interfaces:**
- Consumes:
  - `pair_calibration.calibrate(seq, cams, sizes, fit, check, tables) -> dict`. Dönen sözlük olduğu gibi JSON'a yazılır.
  - `epipolar.calibrate_fundamental`, `epipolar.fit_tabletop`.
  - Epipolar dosya biçimi pilottaki gibidir: `sequence, cameras, image_sizes, fit, check, tabletop`.
- Produces: Görev 6'nın kullandığı `configs/E_s01_rig.json`.

- [ ] **Adım 1: Başarısız testi yaz.** `test_e_s01_rig_loads` testini yaz ve çalıştır. Beklenen: FAIL (dosya yok).
- [ ] **Adım 2: Zemin cam14→cam15.**
  - İki arka plan ve 180. kare üzerinde iki görüntüde de görülen zemin temas noktaları seçilir: masa ve sandalye ayakları, duvar–zemin köşeleri, buzdolabı tabanı.
  - En az 8 uyum ve 3 kontrol çifti seçilir. Noktalar ortak alanın yakınına, uzağına ve yanlarına yayılmalı.
  - `tables=[]` ile `calibrate` çağrılır ve dosya yazılır. Hata verirse noktalar düzeltilir, eşik değiştirilmez.
  - `crops --key fit` ve `--key check` ile kırpıntılar kaydedilir.
- [ ] **Adım 3: Zemin cam13→cam15.** Adım 2'deki gibi. cam13 ile cam15 arasında 8+3 güvenilir ortak zemin noktası bulunamazsa `E_s01_cam14_cam13.json` yazılır ve rig'de `["E_s01_cam15_cam14.json", "E_s01_cam14_cam13.json"]` zinciri kullanılır.
- [ ] **Adım 4: Oturanları paylaşan çiftlere karar ver.** 100., 180. ve 250. karelerde dört kameradaki oturan kişiler karşılaştırılır. Aynı oturan kişiyi en az bir karede gören her çift (cam15–cam16 hariç) listelenir ve kararın gerekçesi Görev 6 belgesine yazılır.
- [ ] **Adım 5: Her seçilen çift için epipolar dosyası.**
  - `sift` adayları alınır.
  - Farklı yükseklik ve derinliklerde en az 16 uyum çifti kullanılır. Kontrol için en az 3 elle seçilmiş çift olur ve bunlar uyumda yer almaz.
  - Masa üstünde, aynı yükseklikte en az 6 köşe çifti `tabletop` olarak eklenir.
  - `calibrate_fundamental` ve `fit_tabletop` doğrulamasından geçmeli. SIFT bu çiftte 16'dan az inlier verirse eksik noktalar elle seçilir.
- [ ] **Adım 6: Ortak masa eşlemesi.** Her kameranın `zones.json` masa numaraları kırpıntılarla karşılaştırılır. Ortak numara cam15 numarasıdır; cam15'te görünmeyen masalara 6'dan başlayan numaralar verilir. Sonuç rig'in `tables` alanına yazılır.
- [ ] **Adım 7: `configs/E_s01_rig.json` dosyasını yaz.**
- [ ] **Adım 8: Doğrula.**
  - `PY -m unittest discover -s tests`. Beklenen: `test_e_s01_rig_loads` dahil hepsi OK.
  - `PY tools/calib_assist.py grid --rig configs/E_s01_rig.json`. Beklenen: `grid_all.jpg` dosyasında ızgara dört kamerada zemine oturur.

### Görev 6: Uçtan uca çalıştırma, elle kontrol ve belgeler

**Files:**
- Modify:
  - `docs/homografi_plan.md`: "Dört kamera" bölümü eklenir. Komut, rig biçimi, kalibrasyon özeti (nokta sayıları, kontrol hataları), sonuç tablosu ve bilinen sorunlar yer alır.
  - `docs/superpowers/specs/2026-11-29-dort-kamera-ortak-kimlik-design.md`: 5. bölümdeki birleşme kuralı onaylanan sapmaya göre güncellenir.
  - `README.md`: Çok kameralı kullanım komutuna dört kamera satırı eklenir.

- [ ] **Adım 1: Çalıştır.** `PY src/run_multicam.py --seq E_s01 --cams 13 14 15 16 --rig configs/E_s01_rig.json` arka planda çalıştırılır. Beklenen: `run.json` `status: complete`, `frames: 315`.
- [ ] **Adım 2: CSV denetimi.**
  - Hiçbir kare ve kamerada yinelenen `G` olmamalı.
  - Kamera başına onaylı, aday ve yerel satır sayıları raporlanır.
  - Her `G` için hangi kameralarda hangi yerel kimliklere bağlandığı listelenir.
- [ ] **Adım 3: Elle kontrol.** 100., 180. ve 250. karelerde en az iki kamerada görünen her kişi için kaynak çözünürlükte yan yana kırpıntılar kaydedilir (`outputs/calibration/check_<kare>.jpg`). Doğru ortak kimlik, yanlış birleşme ve kaçırılan eşleşme sayıları tabloya yazılır. Kabul ölçütleri:
  - Yanlış birleşme sayısı 0.
  - Ön masadaki üç kişi cam15 ve cam16'da ayrı ve doğru `G` alır; başka kamerada görünüyorsa orada da aynı `G`.
  - Ölçütler sağlanmazsa önce kalibrasyon (Görev 5) gözden geçirilir. `SETTINGS` eşikleri ancak kontrol karelerinden gösterilen kanıtla değiştirilir ve değişiklik belgeye yazılır.
- [ ] **Adım 4: İki kameralı pilot.** İki kameralı pilot komutu yeniden çalıştırılır; ön masa sonucu korunmalı.
- [ ] **Adım 5: Belgeleri güncelle.** Üç belge güncellenir ve `PY -m unittest discover -s tests` son kez çalıştırılır. Beklenen: hepsi OK.
