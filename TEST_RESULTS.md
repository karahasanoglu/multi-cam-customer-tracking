# Test sonuçları

24.12.2026, RTX 3060 Laptop, Windows 11, Python 3.11. Testler `tests` dalındadır (`git switch tests`).

| Tür | Kontrol | Başarılı | Başarısız |
|---|---|---|---|
| Birim testleri | 179 | 179 | 0 |
| Sistem ve stres testleri | 20 | 20 | 0 |

```
python -m unittest discover -s tests      # birim testleri, ~10 sn
python -m tests.system.run                # sistem ve stres testleri, ~15 dk, GPU ve klipler gerekir
python -m tests.system.run api clips      # yalnız seçilenler
```

- **Birim testleri** kodun parçalarını küçük, yapay örneklerle sınar. GPU, model ya da klip gerekmez.
- **Sistem ve stres testleri** gerçek dashboard'u, analiz servisini, modelleri ve klipleri çalıştırır.
- Bu testler sistemin **doğru ve dayanıklı çalıştığını** gösterir, modellerin başarısını değil. Model sonuçları:
  [ARCHITECTURE.md](ARCHITECTURE.md#5-sonuçlar).

## Sistem ve stres testleri

### Hatalı istekler (`api`)

Olmayan klip, yanlış parametre, klasör dışına çıkma denemesi, bozuk ve çok uzun veri.

| Kontrol | Ölçülen | Sonuç |
|---|---|---|
| 17 klip listeleniyor | 17 | ✅ |
| 12 hatalı istek doğru kodla reddediliyor | – | ✅ |
| Bozuk veriden sonra sunucu ayakta | – | ✅ |
| Her klibin planı ve önizlemesi var | – | ✅ |

### 17 klibi art arda açma (`clips`)

Her klip başlatılır, 25 kare işlenince bir sonrakine geçilir.

| Kontrol | Ölçülen | Sonuç |
|---|---|---|
| 17 klip art arda başlatılıp değiştiriliyor | 25 kareye ulaşma: ilk 11 sn, sonra ortanca 5.3 sn | ✅ |
| Değiştirilen analizlerden süreç kalmıyor | 0 artık süreç | ✅ |
| Bellek birikmiyor | 3. klipte 2693 MB, 17. klipte 2910 MB | ✅ |
| Dashboard ölünce servis de kapanıyor | – | ✅ |

### Yük altında tam analiz (`load`)

Bir klip baştan sona işlenirken 30 istemci sürekli istek gönderir; ortasında duraklatılır.

| Kontrol | Ölçülen | Sonuç |
|---|---|---|
| Duraklatınca işleme duruyor | 62 -> 62 | ✅ |
| 30 istemci altında analiz tamamlanıyor | 338/338 kare, 103 sn (6 sn duraklatma dahil) | ✅ |
| İstekler hatasız | 11436 istek, 0 hata; ortanca 7 ms, p95 29 ms, en uzun 521 ms | ✅ |
| Oturum kaydediliyor | – | ✅ |

### Çökme ve hızlı aç / kapa (`crash`)

Analiz servisi zorla öldürülür; sonra 10 kez hızla başlatılıp durdurulur.

| Kontrol | Ölçülen | Sonuç |
|---|---|---|
| Servis çökünce dashboard ayakta, hata bildiriyor | arayüzde hata iletisi görünüyor | ✅ |
| Servis yeniden başlatılıyor | – | ✅ |
| 10 hızlı başlat / durdur sonrası çalışıyor | – | ✅ |

### En uzun klip (`long`)

E_s05: 1318 kare, 4 kamera.

| Kontrol | Ölçülen | Sonuç |
|---|---|---|
| En uzun klip (E_s05) tamamlanıyor | 1318 kare, 337 sn, kimlik süreci en çok 1 kare geride | ✅ |
| Hız klip boyunca düşmüyor | ilk yarı 4.20, ikinci yarı 4.02 kare/sn | ✅ |
| Bellek sınırlı | 3155 -> 3860 MB | ✅ |

### Pencereli kimlik yöntemi (`window`)

Dashboard'un kullanmadığı ikinci yöntem ve kesin sonuç adımı.

| Kontrol | Ölçülen | Sonuç |
|---|---|---|
| Pencereli kimlik yöntemi ve kesin sonuç | 143 sn | ✅ |

### Çevrimdışı akış (`offline`)

Takipten sunum videosuna bütün adımlar.

| Kontrol | Ölçülen | Sonuç |
|---|---|---|
| Çevrimdışı akış bütün çıktıları üretiyor | 183 sn | ✅ |

### Aynı sonuç kontrolü

F_s06 klibi, kod yeniden düzenlenmeden önceki sürümle ve bugünkü sürümle işlendi. 13.850 kutunun hepsinde numara, personel
bilgisi ve numaranın kaynağı aynı çıktı ✅. Bu karşılaştırma elle yapıldı, test programının parçası değildir.

### Testlerin bulduğu ve düzeltilen hatalar

| Hata | Düzeltme |
|---|---|
| Dashboard, `/../../config.py` gibi adreslerle klasörünün dışındaki dosyaları veriyordu | Klasör dışı yol artık 404 alır |
| Bozuk `after` değeri bağlantıyı koparıyordu | Artık 400 döner |
| Yarıda bırakılan her analiz bellekte yaklaşık 170 MB bırakıyordu (17 klipte 2,8 → 5,2 GB) | Oturumun iş parçacıkları kapatılıyor |

### Sınırlar

- Hız, dört kamera birlikte yaklaşık 4 kare/sn ölçüldü; kaynak 5 kare/sn olduğu için uzun klipte yayın gerçek zamanın
  gerisinde kalır.
- Saatlerce süren kesintisiz çalışma ve başka ekran kartları denenmedi.

## Birim testleri

### Kamera kalibrasyonu (`test_bundle_calib.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_floor_homography_matches_projection` | Zemin noktalarının görüntüye izdüşümü kamera modeliyle aynı | ✅ |
| `test_to_plan_inverts_raw_projection` | Görüntüden zemine dönüş, izdüşümün tersi | ✅ |
| `test_rotation_from_vanishing_directions` | Kaçış noktalarından kameranın dönmesi doğru bulunuyor | ✅ |
| `test_recovers_lens_focal_and_floor` | Kalibrasyon, bilinen lens, odak ve zemini geri buluyor | ✅ |
| `test_solve_camera_subset_ignores_other_cameras_lines` | Kameraların bir kısmı çözülürken ötekilerin çizgileri karışmıyor | ✅ |
| `test_helpers_are_exact_on_true_cameras` | Doğrulama ölçümleri kusursuz kameralarda sıfır hata veriyor | ✅ |
| `test_v1_and_v8_respect_non_default_cams_and_missing_cam_subsample` | Doğrulama, farklı kamera listesinde ve eksik kamerada da çalışıyor | ✅ |

### Dashboard ve oturum kaydı (`test_dashboard.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_clips_are_numbered_inside_their_venue` | Klipler mekân içinde sırayla numaralanıyor | ✅ |
| `test_only_live_sessions_are_served` | Yalnız canlı oturumlar sunuluyor | ✅ |
| `test_saved_tracks_are_the_shown_boxes` | Kaydedilen izler ekranda gösterilen kutularla aynı | ✅ |
| `test_start_clears_only_old_sessions` | Açılışta yalnız eski oturumlar siliniyor | ✅ |
| `test_second_server_cannot_take_the_port` | İkinci bir sunucu aynı portu alamıyor | ✅ |
| `test_number_shown_as_staff_stays_staff_in_the_record` | Ekranda personel gösterilen numara sonradan başka numarayla birleşse de kayıtta personel kalır | ✅ |

### Lens bozulması düzeltmesi (`test_lens.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_zero_k_is_identity` | Bozulma katsayısı 0 iken nokta değişmiyor | ✅ |
| `test_round_trip` | Düzeltip geri bozunca aynı nokta çıkıyor | ✅ |
| `test_center_and_corners_stay_and_inner_points_stay_inside` | Merkez ve köşeler sabit, iç noktalar içeride kalıyor | ✅ |
| `test_barrel_correction_moves_mid_edge_points_toward_center` | Fıçı bozulmasında kenar noktaları doğru yöne kayıyor | ✅ |
| `test_undistort_image_moves_pixel_like_points` | Görüntü, noktalarla aynı biçimde düzeliyor | ✅ |
| `test_barrel_out_of_frame_point_does_not_wrap_or_explode` | Görüntü dışındaki nokta aşırı değerlere gitmiyor | ✅ |

### Elle numara düzeltmeleri, personel ve sıra kuralları (`test_live_fixes.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_number_changes_only_in_its_camera_and_frames` | Düzeltme yalnız yazılan kamera ve karelerde uygulanıyor | ✅ |
| `test_swap_is_done_in_one_pass_and_survives_a_merge` | İki numaranın takası tek seferde yapılıyor, birleşmeden sonra da geçerli | ✅ |
| `test_list_file_is_valid` | Düzeltme dosyası geçerli biçimde | ✅ |
| `test_recognised_staff_stays_staff` | Tanınan personel, personel olarak kalıyor | ✅ |
| `test_a_few_early_hits_are_not_enough` | Baştaki birkaç benzerlik personel saymaya yetmiyor | ✅ |
| `test_person_beside_a_table_seen_in_the_zone_by_one_camera` | Masa yanındaki kişi tek kameranın görmesiyle sırada sayılmıyor | ✅ |
| `test_half_of_the_cameras_is_not_enough_beside_a_table` | Masa yanında kameraların yarısının görmesi de yetmiyor | ✅ |
| `test_waiting_person_is_kept` | Gerçekten bekleyen kişi sırada kalıyor | ✅ |

### Pencereli kimlik (`test_live_ids.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_logs_the_source_without_changing_display_ids` | Numaranın kaynağı kaydediliyor, ekrandaki numara değişmiyor | ✅ |

### Canlı numara takibi (`test_live_tracker.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_startup_is_published_at_once_and_numbers_agree_across_cameras` | Açılışta numaralar hemen veriliyor ve kameralarda aynı | ✅ |
| `test_local_track_ids_of_the_old_tracker_do_not_matter` | Yerel takipçinin iz numaraları sonucu etkilemiyor | ✅ |
| `test_newcomer_gets_a_new_number` | Yeni gelen kişi yeni numara alıyor | ✅ |
| `test_number_that_jumps_to_a_stranger_is_handed_over` | Yabancıya sıçrayan numara devrediliyor | ✅ |
| `test_short_clip_is_flushed_and_empty_frames_are_accepted` | Kısa klip sonuna kadar yayınlanıyor, boş kareler sorun çıkarmıyor | ✅ |
| `test_final_numbers_come_once_per_frame_in_order` | Kesin numaralar her kare için bir kez ve sırayla geliyor | ✅ |
| `test_a_number_that_comes_back_is_not_shown_as_changed` | Geri dönen numara ekranda değişmiş görünmüyor | ✅ |
| `test_cameras_that_agree_in_3d_share_the_number` | 3B'de uyuşan kameralar aynı numarayı gösteriyor | ✅ |
| `test_memory_stays_bounded` | Bellek sınırlı kalıyor | ✅ |
| `test_lookup_follows_merges_and_waits_for_pending_rows` | Numara sorgusu birleşmeleri izliyor, hazır olmayanı bekliyor | ✅ |
| `test_final_numbers_replace_the_quick_ones` | Kesin numara, hızlı verilenin yerine geçiyor | ✅ |
| `test_guest_leaning_on_the_counter_is_not_staff` | Kasaya yaslanan müşteri personel sayılmıyor | ✅ |
| `test_staff_is_decided_over_the_whole_life_of_a_number` | Personel kararı numaranın bütün ömrüne bakıyor | ✅ |
| `test_missing_person_of_the_table_takes_the_extra_number` | Masada eksik görünen kişi oradaki fazla numarayı alıyor | ✅ |
| `test_numbers_seen_together_stay_apart` | Birlikte görülen iki numara ayrı kalıyor | ✅ |
| `test_number_born_on_a_ghost_box_gives_the_seat_back` | Hayalet kutuda doğan numara yeri geri veriyor | ✅ |
| `test_other_place_at_the_table_stays_apart` | Masanın başka yerindeki kişi ayrı kalıyor | ✅ |
| `test_short_look_is_not_enough` | Kısa süreli bakış karar için yetmiyor | ✅ |
| `test_neighbour_table_needs_an_old_number_at_the_same_place` | Komşu masada birleşme için aynı yerde eski numara gerekiyor | ✅ |
| `test_box_buried_under_someone_else_is_not_drawn` | Başkasının altında kalan kutu çizilmiyor | ✅ |
| `test_wrong_number_is_corrected_only_on_the_screen` | Yanlış numara yalnız ekranda düzeltiliyor | ✅ |
| `test_second_box_of_the_hidden_person_is_not_drawn` | Gizli kişinin ikinci kutusu çizilmiyor | ✅ |
| `test_other_people_are_untouched` | Düzeltme başka kişilere dokunmuyor | ✅ |
| `test_far_and_different_person_is_not_merged` | Uzakta doğan ve benzemeyen kişi birleştirilmiyor | ✅ |
| `test_same_look_or_same_place_is_merged` | Benzeyen ya da aynı yerdeki kişi birleştiriliyor | ✅ |
| `test_unseen_person_waits_but_not_forever` | Görünmeyen kişi bekleniyor, ama sonsuza kadar değil | ✅ |
| `test_two_numbers_on_one_spot_become_the_older` | Aynı noktadaki iki numara eskisinde birleşiyor | ✅ |
| `test_neighbours_and_people_seen_together_stay_apart` | Yan yana ve birlikte görülen kişiler ayrı kalıyor | ✅ |
| `test_number_that_changes_in_every_camera_is_kept` | Bütün kameralarda birden değişen numara korunuyor | ✅ |
| `test_one_camera_or_a_newcomer_elsewhere_is_not_enough` | Tek kamera ya da başka yerdeki yeni kişi buna yetmiyor | ✅ |
| `test_people_swapped_in_one_camera_are_put_back` | Bir kamerada takas olan kişiler düzeltiliyor | ✅ |
| `test_number_seen_only_in_one_camera_joins_the_person` | Tek kamerada kalan numara doğru kişiye katılıyor | ✅ |
| `test_correct_numbers_and_a_single_sighting_change_nothing` | Doğru numaralar ve tek seferlik görüntü bir şey değiştirmiyor | ✅ |
| `test_stranger_in_one_camera_keeps_the_own_number` | Tek kameradaki yabancı kendi numarasını koruyor | ✅ |
| `test_old_number_returns_to_its_person` | Takılı kalan eski numara sahibine dönüyor | ✅ |
| `test_the_other_person_gets_the_own_number_back` | Öteki kişi de kendi numarasını geri alıyor | ✅ |
| `test_waits_for_repeated_evidence` | Geri verme için kanıtın tekrarlanması bekleniyor | ✅ |
| `test_number_still_on_its_own_person_is_kept` | Hâlâ kendi sahibinde olan numaraya dokunulmuyor | ✅ |
| `test_short_hidden_number_seen_by_one_camera_is_not_drawn` | Tek kameranın gördüğü kısa, gizli numara çizilmiyor | ✅ |
| `test_clear_or_confirmed_or_lasting_people_are_drawn_from_the_start` | Net, doğrulanmış ya da uzun süren kişi baştan çiziliyor | ✅ |
| `test_hidden_box_is_not_a_person_on_the_page` | Gizlenen kutu sayfada kişi sayılmıyor | ✅ |
| `test_only_thin_boxes_on_the_side_edge_are_dropped` | Yalnız yan kenardaki ince kutular atılıyor | ✅ |
| `test_mix_up_is_repaired_back_to_the_overlap` | Karışan numaralar örtüşme anına kadar geriye düzeltiliyor | ✅ |
| `test_person_hidden_at_the_moment_of_repair_is_repaired_too` | Onarım anında görünmeyen kişi de düzeltiliyor | ✅ |
| `test_published_frames_are_left_alone` | Yayınlanmış kareler değiştirilmiyor | ✅ |
| `test_registered_look_is_staff_and_guest_is_not` | Kayıtlı görünüş personel sayılıyor, müşteri sayılmıyor | ✅ |
| `test_one_time_likeness_does_not_make_staff` | Tek seferlik benzerlik personel yapmıyor | ✅ |
| `test_staff_follows_a_merged_number` | Personel bilgisi birleşen numaraya geçiyor | ✅ |
| `test_known_staff_stays_staff_without_counter_boxes` | Bilinen personel kasadan uzakta da personel kalıyor | ✅ |

### Kameraların eşzamanlanması (`test_multicam.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_sync_gap_or_short_camera` | Kare atlayan ya da kısa kalan kamera hata veriyor | ✅ |
| `test_videos_stop_at_the_shortest` | Videolar en kısa olanda birlikte bitiyor | ✅ |
| `test_compose_panes_layouts` | Dörtlü görüntü yerleşimi doğru | ✅ |

### Çevrimdışı numara düzeltmeleri (`test_offline_ids.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_a_merge_applies_from_the_start` | Birleşme klibin başından itibaren geçerli | ✅ |
| `test_a_merge_chain_resolves_to_the_last_survivor` | Zincirleme birleşme son numarada bitiyor | ✅ |
| `test_a_slice_inside_one_local_track_returns_to_its_id` | İz içindeki kısa yanlış dilim kendi numarasına dönüyor | ✅ |
| `test_a_long_slice_is_kept` | Uzun dilim korunuyor | ✅ |
| `test_a_slice_is_kept_when_the_id_is_on_another_local_track_of_that_camera` | Numara o kamerada başka izdeyse dilim korunuyor | ✅ |
| `test_a_slice_only_at_the_start_or_end_is_not_filled` | Yalnız başta ya da sonda olan dilim doldurulmuyor | ✅ |
| `test_queue_relabels_apply_from_leaving_the_queue` | Sıra düzeltmesi, sıradan çıkıştan itibaren geçerli | ✅ |
| `test_a_queue_relabel_is_never_filled_back` | Sıra düzeltmesi geri doldurulmuyor | ✅ |
| `test_filled_boxes_counts_actual_rows_with_frame_gaps` | Kare boşluklarında yalnız gerçek satırlar sayılıyor | ✅ |
| `test_chained_relabels_apply_sequentially` | Zincirleme numara değişiklikleri sırayla uygulanıyor | ✅ |

### "Aynı kişi mi?" kanıtının öğrenilmesi (`test_pair_llr.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_the_curve_rises_with_the_score_and_is_clipped` | Benzerlik arttıkça olasılık artıyor ve sınırlı kalıyor | ✅ |
| `test_self_labels_come_from_transitive_matches_and_same_camera_exclusions` | Etiketler verinin kendisinden doğru çıkarılıyor | ✅ |
| `test_a_missing_appearance_adds_nothing` | Görünüş bilgisi yoksa katkısı sıfır | ✅ |
| `test_without_enough_samples_hard_constraints_still_separate_people` | Örnek azsa kesin kurallar yine kişileri ayırıyor | ✅ |
| `test_em_rounds_zero_succeeds_without_unbound_error` | Yineleme sayısı 0 iken hata vermiyor | ✅ |
| `test_em_refines_curves_when_samples_meet_threshold` | Yeterli örnekte eğriler yinelemeyle iyileşiyor | ✅ |
| `test_a_track_that_resumes_nearby_is_linked_in_time` | Yakında yeniden başlayan iz öncekine bağlanıyor | ✅ |
| `test_a_temporal_link_never_crosses_a_scene_cut` | Bağ, sahne kesmesinin üzerinden geçmiyor | ✅ |
| `test_one_id_is_never_on_two_boxes_of_a_camera_frame` | Bir karede aynı numara iki kutuda olmuyor | ✅ |
| `test_camera_normalisation_removes_a_camera_tint` | Kameranın renk farkı gideriliyor | ✅ |

### Etiketsiz kalite denetimi (`test_qa.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_correct_ids_raise_no_alarm` | Doğru numaralarda alarm yok | ✅ |
| `test_two_people_under_one_id_contradict_in_3d` | Tek numaradaki iki kişi 3B çelişkisiyle yakalanıyor | ✅ |
| `test_an_id_that_changes_mid_clip_is_a_ghost_link` | Klip ortasında değişen numara yakalanıyor | ✅ |
| `test_one_id_on_two_boxes_of_a_camera_is_a_duplicate` | Bir kamerada iki kutudaki aynı numara yakalanıyor | ✅ |
| `test_a_triangulated_jump_is_counted` | Zeminde ani sıçrama sayılıyor | ✅ |
| `test_empty_and_no_id_rows_return_zeroed_qa` | Boş ve numarasız veri sıfır değer veriyor | ✅ |
| `test_visible_cams_applies_lens_distortion` | Görüş alanı hesabı lens bozulmasını kullanıyor | ✅ |
| `test_orphans_counts_only_true_single_cam_including_seated` | Yalnız gerçekten tek kamerada kalanlar sayılıyor | ✅ |
| `test_scene_cut_excludes_false_ghost_links_and_spatial_breaks` | Sahne kesmesi yanlış alarm üretmiyor | ✅ |
| `test_bimodal_flicker_pair_error_and_border_exemption` | Karışık görünüş, titreme ve kenar istisnası doğru | ✅ |
| `test_every_observation_is_recorded_with_its_floor_position` | Her gözlem zemin konumuyla kaydediliyor | ✅ |
| `test_pair_rows_carry_the_triangulated_position` | Kamera çifti kayıtları 3B konumu taşıyor | ✅ |
| `test_the_detail_keeps_the_verdict_and_measures_a_contradiction` | Ayrıntılı hesap aynı kararı veriyor, çelişkiyi ölçüyor | ✅ |
| `test_old_evidence_without_records_still_loads` | Eski biçimli kanıt dosyası okunuyor | ✅ |

### Dört kameranın birlikte yüklenmesi (`test_rig.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_projections_are_exact_in_corrected_pixels` | Düzeltilmiş görüntüde izdüşüm tam | ✅ |
| `test_a_camera_without_a_model_is_refused` | Modeli olmayan kamera reddediliyor | ✅ |
| `test_the_same_table_seen_by_two_cameras_lands_on_one_spot` | İki kameranın gördüğü masa zeminde aynı yere düşüyor | ✅ |

### Tek kamera akışı ve dosyalar (`test_runtime.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_role_merge_and_table_return` | Personel rolü, iz birleşmesi ve masaya dönüş doğru | ✅ |
| `test_a_customer_who_waited_at_the_counter_stops_being_staff_at_a_table` | Kasada bekleyip masaya oturan kişi personel sayılmıyor | ✅ |
| `test_relink_collision_and_expiry` | İz yeniden bağlama, çakışma ve süre dolması doğru | ✅ |
| `test_features_batch_and_gap` | Duruş özellikleri toplu işlemde ve kare boşluğunda doğru | ✅ |
| `test_mirror_removes_detection_and_keypoints` | Aynadaki tespitler iskeletleriyle siliniyor | ✅ |
| `test_zones_legacy_ids_and_size` | Eski biçimli bölge dosyası ve görüntü boyutu destekleniyor | ✅ |
| `test_source_clock_and_resource_release` | Video zamanı doğru, dosyalar kapatılıyor | ✅ |
| `test_corrupt_jpeg_and_partial_output` | Bozuk JPEG hata veriyor, yarım çıktı ayrı kalıyor | ✅ |
| `test_quit_and_failed_writer_keep_previous_output` | Çıkış ve yazma hatası önceki sonucu bozmuyor | ✅ |
| `test_reid_clamps_border_and_out_of_bounds_boxes` | Görüntü dışına taşan kutular kırpılıyor | ✅ |
| `test_relinker_never_merges_tracks_that_coexisted` | Aynı anda görünen izler birleştirilmiyor | ✅ |
| `test_scene_remap_resolves_chained_merges` | Zincirleme iz birleşmeleri çözülüyor | ✅ |
| `test_counter_standing_and_table_state_leave_rules` | Kasa önü ve masadan kalkma kuralları doğru | ✅ |

### Masa ve sıra istatistikleri (`test_table_stats.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_groups_by_shared_table_when_camera_local_tables_differ` | Kameralar masayı farklı numaralasa da ortak masada toplanıyor | ✅ |
| `test_occupancy_ratio_never_exceeds_one_due_to_rounding` | Doluluk oranı 1'i aşmıyor | ✅ |
| `test_zero_duration_rejected_session_is_removed_without_nan` | Süresi sıfır oturum hatasız siliniyor | ✅ |
| `test_empty_or_unassigned_tracks_do_not_crash` | Boş ya da masasız veri çökertmiyor | ✅ |
| `test_person_who_never_left_stays_seated` | Masadan hiç kalkmayan kişi oturuyor kalıyor | ✅ |
| `test_seating_is_not_extended_when_the_person_does_not_sit_again` | Yeniden oturmayanın oturuşu uzatılmıyor | ✅ |

### Çevrimdışı ortak kimlik (`test_tracklet_ids.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_a_box_behind_another_is_less_visible` | Arkadaki kutunun görünürlüğü daha düşük | ✅ |
| `test_each_person_gets_one_id_in_both_cameras` | Kişi iki kamerada tek numara alıyor | ✅ |
| `test_tracks_seen_together_in_one_camera_never_share_an_id` | Aynı kamerada birlikte görülen izler numara paylaşmıyor | ✅ |
| `test_a_short_overlap_at_a_hand_over_is_allowed` | İz devrinde kısa örtüşmeye izin veriliyor | ✅ |
| `test_a_queue_relabel_splits_the_local_track` | Sıra düzeltmesi yerel izi bölüyor | ✅ |
| `test_a_scene_cut_is_a_change_in_every_camera_at_once` | Sahne kesmesi, bütün kameralarda aynı anda değişim demek | ✅ |
| `test_tracks_running_through_a_scene_cut_are_split` | Kesmeden geçen izler bölünüyor | ✅ |
| `test_a_missing_table_is_not_a_contradiction` | Masa bilgisinin eksik olması çelişki sayılmıyor | ✅ |
| `test_a_contradiction_from_a_box_cut_by_the_image_border_does_not_count` | Kenardan kesilen kutunun çelişkisi sayılmıyor | ✅ |
| `test_a_track_that_changes_appearance_is_split` | Görünüşü değişen iz bölünüyor | ✅ |
| `test_a_short_lone_piece_rejoins_its_track_unless_a_hard_cut_separates_them` | Kısa parça izine dönüyor, kesin kesme varsa dönmüyor | ✅ |
| `test_pieces_of_a_split_track_are_tied_unless_a_hard_cut_separates_them` | Bölünen parçalar birbirine bağlı, kesin kesme varsa değil | ✅ |
| `test_ambiguous_agreements_are_downweighted_by_multiplicity_squared` | Belirsiz uyumlar daha az sayılıyor | ✅ |
| `test_a_short_lone_track_joins_the_cluster_it_agrees_with` | Kısa yalnız iz uyduğu kişiye katılıyor | ✅ |
| `test_local_search_moves_a_node_to_the_cluster_it_belongs_to` | Yerel arama parçayı doğru kişiye taşıyor | ✅ |
| `test_two_halves_of_a_person_merge_once_the_blocking_box_moves_out` | Engelleyen kutu çekilince kişinin iki yarısı birleşiyor | ✅ |
| `test_an_evidence_less_piece_returns_to_its_track` | Kanıtsız parça izine dönüyor | ✅ |
| `test_the_evidence_survives_a_save` | Kanıt kaydedilip aynen geri okunuyor | ✅ |
| `test_observations_does_not_block_subsequent_add` | Okuma, sonradan veri eklemeyi engellemiyor | ✅ |
| `test_merge_blocked_never_decreases_objective` | Birleştirme adımı sonucu kötüleştirmiyor | ✅ |
| `test_exact_multicut_and_bound_handle_empty_edges` | Kesin çözücü boş veriyle çalışıyor | ✅ |
| `test_end_looks_applies_camera_normalizer_when_enabled` | İz sonu görünüşünde kamera düzeltmesi uygulanıyor | ✅ |
| `test_temporary_occlusion_is_not_split_by_persistent_filter` | Geçici örtülme izi böldürmüyor | ✅ |
| `test_swap_and_takeover_appearance_cuts` | Takas ve devralma görünüşten yakalanıyor | ✅ |
| `test_resolve_duplicates_falls_back_to_no_id_without_positive_alt` | Uygun aday yoksa fazla kutu numarasız kalıyor | ✅ |

### Zemin planında çevrimiçi takip (`test_world_tracking.py`)

| Test | Ne anlama gelir | Sonuç |
|---|---|---|
| `test_person_seen_by_two_cameras_has_one_id_from_the_first_frame` | İki kameranın gördüğü kişi ilk kareden tek numaralı | ✅ |
| `test_person_seen_by_one_camera_gets_an_id_at_once` | Tek kameranın gördüğü kişi hemen numara alıyor | ✅ |
| `test_two_people_keep_separate_ids` | İki kişi ayrı numara koruyor | ✅ |
| `test_seated_people_need_the_same_table` | Oturanlar için aynı masa gerekiyor | ✅ |
| `test_tracks_one_camera_showed_together_are_never_merged` | Bir kamerada birlikte görülenler birleştirilmiyor | ✅ |
| `test_a_seated_id_handed_to_a_walker_is_taken_back_at_once` | Yürüyene kayan oturan numarası hemen geri alınıyor | ✅ |
| `test_a_seated_id_handed_to_someone_standing_in_front_is_released` | Önde duran kişiye kayan numara bırakılıyor | ✅ |
| `test_a_person_who_stands_up_keeps_the_id` | Ayağa kalkan kişi numarasını koruyor | ✅ |
| `test_ids_swapped_in_the_queue_are_given_back_after_it` | Sırada takas olan numaralar çıkışta geri veriliyor | ✅ |
| `test_a_swap_back_is_not_undone_when_the_other_one_has_left_too` | Öteki kişi de çıkınca düzeltme bozulmuyor | ✅ |
| `test_a_leaver_swapped_onto_someone_still_inside_stays_in_the_queue` | İçeridekiyle takas olan kişi doğru işleniyor | ✅ |
| `test_people_still_in_the_queue_are_not_relabelled_from_their_look_inside` | Hâlâ sırada olanlar yeniden numaralanmıyor | ✅ |
| `test_one_frame_shown_together_does_not_keep_one_person_apart` | Tek kare birlikte görünme aynı kişiyi ayırmıyor | ✅ |
| `test_tracks_shown_together_for_several_frames_stay_apart` | Birkaç kare birlikte görünen izler ayrı kalıyor | ✅ |
| `test_the_id_seen_in_more_camera_frames_survives_a_merge` | Daha çok karede görülen numara kalıyor | ✅ |
| `test_on_a_tie_a_merged_id_resolves_to_the_older_one` | Eşitlikte eski numara kalıyor | ✅ |
| `test_to_plane_rejects_behind_camera_and_singular_plane` | Kamera arkası ve geçersiz düzlem reddediliyor | ✅ |
| `test_queue_swap_still_recovers_after_track_merge` | İz birleşmesinden sonra da sıra takası düzeliyor | ✅ |

