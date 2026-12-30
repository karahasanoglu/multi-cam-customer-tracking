# Test results

24 December 2026, RTX 3060 Laptop, Windows 11, Python 3.11. The tests are on the `tests` branch (`git switch tests`).

| Type | Checks | Passed | Failed |
|---|---|---|---|
| Unit tests | 179 | 179 | 0 |
| System and stress tests | 20 | 20 | 0 |

```
python -m unittest discover -s tests      # unit tests, ~10 s
python -m tests.system.run                # system and stress tests, ~15 min, needs the GPU and the clips
python -m tests.system.run api clips      # only the selected ones
```

- **Unit tests** check parts of the code with small synthetic examples. They need no GPU or clips; one test loads
  `models/posture_lstm.pt`.
- **System and stress tests** run the real dashboard, analysis service, models and clips.
- These tests show that the system **works correctly and robustly**, not how accurate the models are. Model results:
  [ARCHITECTURE.md](ARCHITECTURE.md#5-results).

## System and stress tests

### Invalid requests (`api`)

Missing clip, wrong parameters, attempts to leave the folder, corrupt and oversized data.

| Check | Measured | Result |
|---|---|---|
| 17 clips are listed | 17 | ✅ |
| 12 invalid requests are rejected with the right code | – | ✅ |
| The server is still up after corrupt data | – | ✅ |
| Every clip has a plan and a preview | – | ✅ |

### Opening 17 clips in a row (`clips`)

Every clip is started, and the next one is opened after 25 frames are processed.

| Check | Measured | Result |
|---|---|---|
| 17 clips are started and switched in a row | time to reach 25 frames: first 11 s, then median 5.3 s | ✅ |
| Replaced analyses leave no process behind | 0 leftover processes | ✅ |
| Memory does not build up | 2693 MB at clip 3, 2910 MB at clip 17 | ✅ |
| The service closes when the dashboard dies | – | ✅ |

### Full analysis under load (`load`)

30 clients send requests continuously while a clip is processed end to end; it is paused midway.

| Check | Measured | Result |
|---|---|---|
| Processing stops when paused | 62 -> 62 | ✅ |
| The analysis finishes with 30 clients | 338/338 frames, 103 s (including a 6 s pause) | ✅ |
| Requests have no errors | 11436 requests, 0 errors; median 7 ms, p95 29 ms, longest 521 ms | ✅ |
| The session is saved | – | ✅ |

### Crash and quick start / stop (`crash`)

The analysis service is killed, then started and stopped quickly 10 times.

| Check | Measured | Result |
|---|---|---|
| When the service crashes the dashboard stays up and reports the error | the error message is visible in the interface | ✅ |
| The service is launched again | – | ✅ |
| Works after 10 quick starts / stops | – | ✅ |

### Longest clip (`long`)

E_s05: 1318 frames, 4 cameras.

| Check | Measured | Result |
|---|---|---|
| The longest clip (E_s05) finishes | 1318 frames, 337 s, the identity process is at most 1 frame behind | ✅ |
| Speed does not drop along the clip | first half 4.20, second half 4.02 frames/s | ✅ |
| Memory is bounded | 3155 -> 3860 MB | ✅ |

### Windowed identity method (`window`)

The second method, not used by the dashboard, and its final-result step.

| Check | Measured | Result |
|---|---|---|
| Windowed identity method and final result | 143 s | ✅ |

### Offline flow (`offline`)

Every step from tracking to the presentation video.

| Check | Measured | Result |
|---|---|---|
| The offline flow produces all outputs | 183 s | ✅ |

### Same-result check

The F_s06 clip was processed with the version before the code was restructured and with the version of 24 December 2026. The
number, the staff flag and the source of the number were the same for all 13,850 boxes ✅. This comparison was done by hand
and is not part of the test program.

### Bugs found by the tests and resolved

| Bug | Solution |
|---|---|
| The dashboard served files outside its folder for addresses such as `/../../config.py` | A path outside the folder now gets 404 |
| A malformed `after` value dropped the connection | It now returns 400 |
| Every analysis stopped midway left about 170 MB in memory (2.8 → 5.2 GB over 17 clips) | The threads of the session are closed |

### Limits

- Speed was measured at about 4 frames/s with four cameras together; since the source is 5 frames/s, the broadcast falls behind
  real time on a long clip.
- Hours of uninterrupted running and other graphics cards were not tried.

## Unit tests

### Camera calibration (`test_bundle_calib.py`)

| Test | What it means | Result |
|---|---|---|
| `test_floor_homography_matches_projection` | The projection of floor points into the image matches the camera model | ✅ |
| `test_to_plan_inverts_raw_projection` | Going back from the image to the floor is the inverse of the projection | ✅ |
| `test_rotation_from_vanishing_directions` | The camera rotation is found correctly from vanishing points | ✅ |
| `test_recovers_lens_focal_and_floor` | The calibration recovers the known lens, focal length and floor | ✅ |
| `test_solve_camera_subset_ignores_other_cameras_lines` | When only some cameras are solved, the lines of the others do not interfere | ✅ |
| `test_helpers_are_exact_on_true_cameras` | The validation measures give zero error on perfect cameras | ✅ |
| `test_v1_and_v8_respect_non_default_cams_and_missing_cam_subsample` | The validation also works with a different camera list and a missing camera | ✅ |

### Dashboard and session recording (`test_dashboard.py`)

| Test | What it means | Result |
|---|---|---|
| `test_clips_are_numbered_inside_their_venue` | Clips are numbered in order within their venue | ✅ |
| `test_only_live_sessions_are_served` | Only live sessions are served | ✅ |
| `test_saved_tracks_are_the_shown_boxes` | The saved tracks are the same as the boxes shown on screen | ✅ |
| `test_start_clears_only_old_sessions` | Only old sessions are deleted at launch | ✅ |
| `test_second_server_cannot_take_the_port` | A second server cannot take the same port | ✅ |
| `test_number_shown_as_staff_stays_staff_in_the_record` | A number shown as staff stays staff in the record even if it later merges with another number | ✅ |

### Lens distortion model (`test_lens.py`)

| Test | What it means | Result |
|---|---|---|
| `test_zero_k_is_identity` | Points do not change when the distortion coefficient is 0 | ✅ |
| `test_round_trip` | Removing the distortion and applying it again gives the same point | ✅ |
| `test_center_and_corners_stay_and_inner_points_stay_inside` | The centre and corners stay fixed, inner points stay inside | ✅ |
| `test_barrel_correction_moves_mid_edge_points_toward_center` | With barrel distortion the edge points move in the right direction | ✅ |
| `test_undistort_image_moves_pixel_like_points` | The image is undistorted in the same way as the points | ✅ |
| `test_barrel_out_of_frame_point_does_not_wrap_or_explode` | A point outside the image does not go to extreme values | ✅ |

### Staff and queue rules (`test_live_fixes.py`)

| Test | What it means | Result |
|---|---|---|
| `test_recognised_staff_stays_staff` | Recognised staff stay staff | ✅ |
| `test_a_few_early_hits_are_not_enough` | A few early similarities are not enough to count as staff | ✅ |
| `test_person_beside_a_table_seen_in_the_zone_by_one_camera` | A person beside a table is not counted as queueing when only one camera sees it | ✅ |
| `test_half_of_the_cameras_is_not_enough_beside_a_table` | Half of the cameras is not enough beside a table either | ✅ |
| `test_waiting_person_is_kept` | A person who is really waiting stays in the queue | ✅ |

### Windowed identity (`test_live_ids.py`)

| Test | What it means | Result |
|---|---|---|
| `test_logs_the_source_without_changing_display_ids` | The source of the number is recorded, the number on screen does not change | ✅ |

### Live number tracking (`test_live_tracker.py`)

| Test | What it means | Result |
|---|---|---|
| `test_startup_is_published_at_once_and_numbers_agree_across_cameras` | At startup numbers are given at once and are the same across cameras | ✅ |
| `test_local_track_ids_of_the_old_tracker_do_not_matter` | The track numbers of the local tracker do not affect the result | ✅ |
| `test_newcomer_gets_a_new_number` | A newcomer gets a new number | ✅ |
| `test_number_that_jumps_to_a_stranger_is_handed_over` | A number that jumps to a stranger is handed over | ✅ |
| `test_short_clip_is_flushed_and_empty_frames_are_accepted` | A short clip is broadcast to its end, empty frames cause no problem | ✅ |
| `test_final_numbers_come_once_per_frame_in_order` | Final numbers come once per frame and in order | ✅ |
| `test_a_number_that_comes_back_is_not_shown_as_changed` | A number that comes back is not shown as changed on screen | ✅ |
| `test_cameras_that_agree_in_3d_share_the_number` | Cameras that agree in 3D show the same number | ✅ |
| `test_memory_stays_bounded` | Memory stays bounded | ✅ |
| `test_lookup_follows_merges_and_waits_for_pending_rows` | A number lookup follows merges and waits for what is not ready | ✅ |
| `test_final_numbers_replace_the_quick_ones` | The final number replaces the one given quickly | ✅ |
| `test_guest_leaning_on_the_counter_is_not_staff` | A customer leaning on the counter is not counted as staff | ✅ |
| `test_staff_is_decided_over_the_whole_life_of_a_number` | The staff decision looks at the whole life of a number | ✅ |
| `test_missing_person_of_the_table_takes_the_extra_number` | A person missing from the table takes the extra number there | ✅ |
| `test_numbers_seen_together_stay_apart` | Two numbers seen together stay apart | ✅ |
| `test_number_born_on_a_ghost_box_gives_the_seat_back` | A number born on a ghost box gives the seat back | ✅ |
| `test_other_place_at_the_table_stays_apart` | A person at another place of the table stays apart | ✅ |
| `test_short_look_is_not_enough` | A short look is not enough for a decision | ✅ |
| `test_neighbour_table_needs_an_old_number_at_the_same_place` | Merging at a neighbouring table needs an old number at the same place | ✅ |
| `test_box_buried_under_someone_else_is_not_drawn` | A box buried under someone else is not drawn | ✅ |
| `test_wrong_number_is_corrected_only_on_the_screen` | A wrong number is changed only on the screen | ✅ |
| `test_second_box_of_the_hidden_person_is_not_drawn` | The second box of a hidden person is not drawn | ✅ |
| `test_other_people_are_untouched` | The change does not touch other people | ✅ |
| `test_far_and_different_person_is_not_merged` | A person who appears far away and looks different is not merged | ✅ |
| `test_same_look_or_same_place_is_merged` | A person who looks alike or is at the same place is merged | ✅ |
| `test_unseen_person_waits_but_not_forever` | An unseen person is waited for, but not forever | ✅ |
| `test_two_numbers_on_one_spot_become_the_older` | Two numbers on the same spot are merged into the older one | ✅ |
| `test_neighbours_and_people_seen_together_stay_apart` | Neighbours and people seen together stay apart | ✅ |
| `test_number_that_changes_in_every_camera_is_kept` | A number that changes in every camera at once is kept | ✅ |
| `test_one_camera_or_a_newcomer_elsewhere_is_not_enough` | A single camera, or a newcomer elsewhere, is not enough for this | ✅ |
| `test_people_swapped_in_one_camera_are_put_back` | People swapped in one camera get their own numbers back | ✅ |
| `test_number_seen_only_in_one_camera_joins_the_person` | A number left in a single camera joins the right person | ✅ |
| `test_correct_numbers_and_a_single_sighting_change_nothing` | Correct numbers and a single sighting change nothing | ✅ |
| `test_stranger_in_one_camera_keeps_the_own_number` | A stranger in one camera keeps their own number | ✅ |
| `test_old_number_returns_to_its_person` | An old number that got stuck returns to its owner | ✅ |
| `test_the_other_person_gets_the_own_number_back` | The other person also gets their own number back | ✅ |
| `test_waits_for_repeated_evidence` | Giving a number back waits for repeated evidence | ✅ |
| `test_number_still_on_its_own_person_is_kept` | A number still on its own person is not touched | ✅ |
| `test_short_hidden_number_seen_by_one_camera_is_not_drawn` | A short, hidden number seen by one camera is not drawn | ✅ |
| `test_clear_or_confirmed_or_lasting_people_are_drawn_from_the_start` | A clear, confirmed or lasting person is drawn from the start | ✅ |
| `test_hidden_box_is_not_a_person_on_the_page` | A hidden box is not counted as a person on the page | ✅ |
| `test_only_thin_boxes_on_the_side_edge_are_dropped` | Only thin boxes on the side edge are dropped | ✅ |
| `test_mix_up_is_repaired_back_to_the_overlap` | Mixed-up numbers are repaired back to the moment of overlap | ✅ |
| `test_person_hidden_at_the_moment_of_repair_is_repaired_too` | A person not visible at the moment of repair is repaired too | ✅ |
| `test_published_frames_are_left_alone` | Published frames are not changed | ✅ |
| `test_registered_look_is_staff_and_guest_is_not` | A registered look counts as staff, a customer does not | ✅ |
| `test_one_time_likeness_does_not_make_staff` | A one-time likeness does not make someone staff | ✅ |
| `test_staff_follows_a_merged_number` | The staff flag passes to the merged number | ✅ |
| `test_known_staff_stays_staff_without_counter_boxes` | Known staff stay staff away from the counter too | ✅ |

### Camera synchronisation (`test_multicam.py`)

| Test | What it means | Result |
|---|---|---|
| `test_sync_gap_or_short_camera` | A camera that skips frames or is too short raises an error | ✅ |
| `test_videos_stop_at_the_shortest` | Videos end together at the shortest one | ✅ |
| `test_compose_panes_layouts` | The layout of the four-camera image is right | ✅ |

### Offline number merging and relabelling (`test_offline_ids.py`)

| Test | What it means | Result |
|---|---|---|
| `test_a_merge_applies_from_the_start` | A merge applies from the start of the clip | ✅ |
| `test_a_merge_chain_resolves_to_the_last_survivor` | A chain of merges ends at the last number | ✅ |
| `test_a_slice_inside_one_local_track_returns_to_its_id` | A short wrong slice inside a track returns to its own number | ✅ |
| `test_a_long_slice_is_kept` | A long slice is kept | ✅ |
| `test_a_slice_is_kept_when_the_id_is_on_another_local_track_of_that_camera` | The slice is kept if the number is on another track of that camera | ✅ |
| `test_a_slice_only_at_the_start_or_end_is_not_filled` | A slice only at the start or end is not filled | ✅ |
| `test_queue_relabels_apply_from_leaving_the_queue` | Relabelling applies from the moment of leaving the queue | ✅ |
| `test_a_queue_relabel_is_never_filled_back` | A queue relabelling is not filled back | ✅ |
| `test_filled_boxes_counts_actual_rows_with_frame_gaps` | Only real rows are counted when there are frame gaps | ✅ |
| `test_chained_relabels_apply_sequentially` | Chained number changes are applied in order | ✅ |

### Learning the "same person?" evidence (`test_pair_llr.py`)

| Test | What it means | Result |
|---|---|---|
| `test_the_curve_rises_with_the_score_and_is_clipped` | The probability rises with the similarity and stays bounded | ✅ |
| `test_self_labels_come_from_transitive_matches_and_same_camera_exclusions` | Labels are derived correctly from the data itself | ✅ |
| `test_a_missing_appearance_adds_nothing` | Without appearance information the contribution is zero | ✅ |
| `test_without_enough_samples_hard_constraints_still_separate_people` | With few samples the hard rules still separate people | ✅ |
| `test_em_rounds_zero_succeeds_without_unbound_error` | No error when the number of iterations is 0 | ✅ |
| `test_em_refines_curves_when_samples_meet_threshold` | With enough samples the curves improve with iterations | ✅ |
| `test_a_track_that_resumes_nearby_is_linked_in_time` | A track that resumes nearby is linked to the previous one | ✅ |
| `test_a_temporal_link_never_crosses_a_scene_cut` | The link does not cross a scene cut | ✅ |
| `test_one_id_is_never_on_two_boxes_of_a_camera_frame` | The same number is never on two boxes in one frame | ✅ |
| `test_camera_normalisation_removes_a_camera_tint` | The colour difference of a camera is removed | ✅ |

### Label-free quality checks (`test_qa.py`)

| Test | What it means | Result |
|---|---|---|
| `test_correct_ids_raise_no_alarm` | Correct numbers raise no alarm | ✅ |
| `test_two_people_under_one_id_contradict_in_3d` | Two people under one number are caught by a 3D contradiction | ✅ |
| `test_an_id_that_changes_mid_clip_is_a_ghost_link` | A number that changes mid-clip is caught | ✅ |
| `test_one_id_on_two_boxes_of_a_camera_is_a_duplicate` | The same number on two boxes of a camera is caught | ✅ |
| `test_a_triangulated_jump_is_counted` | A sudden jump on the floor is counted | ✅ |
| `test_empty_and_no_id_rows_return_zeroed_qa` | Empty data and data without numbers give zero values | ✅ |
| `test_visible_cams_applies_lens_distortion` | The field-of-view calculation uses the lens distortion | ✅ |
| `test_orphans_counts_only_true_single_cam_including_seated` | Only those who are really left in a single camera are counted | ✅ |
| `test_scene_cut_excludes_false_ghost_links_and_spatial_breaks` | A scene cut does not raise false alarms | ✅ |
| `test_bimodal_flicker_pair_error_and_border_exemption` | Mixed appearance, flicker and the border exception are right | ✅ |
| `test_every_observation_is_recorded_with_its_floor_position` | Every observation is recorded with its floor position | ✅ |
| `test_pair_rows_carry_the_triangulated_position` | Camera pair records carry the 3D position | ✅ |
| `test_the_detail_keeps_the_verdict_and_measures_a_contradiction` | The detailed calculation gives the same decision and measures the contradiction | ✅ |
| `test_old_evidence_without_records_still_loads` | An evidence file in the old format is read | ✅ |

### Loading the four cameras together (`test_rig.py`)

| Test | What it means | Result |
|---|---|---|
| `test_projections_are_exact_in_corrected_pixels` | The projection is exact in the undistorted image | ✅ |
| `test_a_camera_without_a_model_is_refused` | A camera without a model is refused | ✅ |
| `test_the_same_table_seen_by_two_cameras_lands_on_one_spot` | A table seen by two cameras lands on the same spot on the floor | ✅ |

### Single-camera flow and files (`test_runtime.py`)

| Test | What it means | Result |
|---|---|---|
| `test_role_merge_and_table_return` | Staff role, track merging and returning to the table are right | ✅ |
| `test_a_customer_who_waited_at_the_counter_stops_being_staff_at_a_table` | A person who waits at the counter and then sits at a table is not counted as staff | ✅ |
| `test_relink_collision_and_expiry` | Relinking of tracks, collisions and expiry are right | ✅ |
| `test_features_batch_and_gap` | Posture features are right in batches and across frame gaps | ✅ |
| `test_mirror_removes_detection_and_keypoints` | Detections in the mirror are removed together with their skeletons | ✅ |
| `test_zones_legacy_ids_and_size` | Zone files in the old format and the image size are supported | ✅ |
| `test_source_clock_and_resource_release` | Video time is right, files are closed | ✅ |
| `test_corrupt_jpeg_and_partial_output` | A corrupt JPEG raises an error, partial output is kept separate | ✅ |
| `test_quit_and_failed_writer_keep_previous_output` | Quitting and a write error do not damage the previous result | ✅ |
| `test_reid_clamps_border_and_out_of_bounds_boxes` | Boxes that extend outside the image are clipped | ✅ |
| `test_relinker_never_merges_tracks_that_coexisted` | Tracks seen at the same time are not merged | ✅ |
| `test_scene_remap_resolves_chained_merges` | Chained track merges are resolved | ✅ |
| `test_counter_standing_and_table_state_leave_rules` | The rules for standing at the counter and leaving a table are right | ✅ |

### Table and queue statistics (`test_table_stats.py`)

| Test | What it means | Result |
|---|---|---|
| `test_groups_by_shared_table_when_camera_local_tables_differ` | People are grouped at the shared table even if cameras number it differently | ✅ |
| `test_occupancy_ratio_never_exceeds_one_due_to_rounding` | The occupancy ratio does not exceed 1 | ✅ |
| `test_zero_duration_rejected_session_is_removed_without_nan` | A sitting of zero duration is removed without an error | ✅ |
| `test_empty_or_unassigned_tracks_do_not_crash` | Empty data or data without tables does not crash | ✅ |
| `test_person_who_never_left_stays_seated` | A person who never leaves the table stays seated | ✅ |
| `test_seating_is_not_extended_when_the_person_does_not_sit_again` | The sitting of a person who does not sit again is not extended | ✅ |

### Offline shared identity (`test_tracklet_ids.py`)

| Test | What it means | Result |
|---|---|---|
| `test_a_box_behind_another_is_less_visible` | The visibility of a box behind another is lower | ✅ |
| `test_each_person_gets_one_id_in_both_cameras` | A person gets one number in two cameras | ✅ |
| `test_tracks_seen_together_in_one_camera_never_share_an_id` | Tracks seen together in the same camera do not share a number | ✅ |
| `test_a_short_overlap_at_a_hand_over_is_allowed` | A short overlap is allowed at a track hand-over | ✅ |
| `test_a_queue_relabel_splits_the_local_track` | A queue relabelling splits the local track | ✅ |
| `test_a_scene_cut_is_a_change_in_every_camera_at_once` | A scene cut means a change in every camera at the same moment | ✅ |
| `test_tracks_running_through_a_scene_cut_are_split` | Tracks running through a cut are split | ✅ |
| `test_a_missing_table_is_not_a_contradiction` | Missing table information is not a contradiction | ✅ |
| `test_a_contradiction_from_a_box_cut_by_the_image_border_does_not_count` | A contradiction from a box cut by the border is not counted | ✅ |
| `test_a_track_that_changes_appearance_is_split` | A track whose appearance changes is split | ✅ |
| `test_a_short_lone_piece_rejoins_its_track_unless_a_hard_cut_separates_them` | A short piece returns to its track, but not across a hard cut | ✅ |
| `test_pieces_of_a_split_track_are_tied_unless_a_hard_cut_separates_them` | Split pieces are tied together, but not across a hard cut | ✅ |
| `test_ambiguous_agreements_are_downweighted_by_multiplicity_squared` | Ambiguous agreements count less | ✅ |
| `test_a_short_lone_track_joins_the_cluster_it_agrees_with` | A short lone track joins the person it agrees with | ✅ |
| `test_local_search_moves_a_node_to_the_cluster_it_belongs_to` | Local search moves a piece to the right person | ✅ |
| `test_two_halves_of_a_person_merge_once_the_blocking_box_moves_out` | Two halves of a person merge once the blocking box moves away | ✅ |
| `test_an_evidence_less_piece_returns_to_its_track` | A piece without evidence returns to its track | ✅ |
| `test_the_evidence_survives_a_save` | The evidence is saved and read back unchanged | ✅ |
| `test_observations_does_not_block_subsequent_add` | Reading does not block adding data later | ✅ |
| `test_merge_blocked_never_decreases_objective` | The merging step does not make the result worse | ✅ |
| `test_exact_multicut_and_bound_handle_empty_edges` | The exact solver works with empty data | ✅ |
| `test_end_looks_applies_camera_normalizer_when_enabled` | Camera normalisation is applied to the appearance at the track end | ✅ |
| `test_temporary_occlusion_is_not_split_by_persistent_filter` | A temporary occlusion does not split the track | ✅ |
| `test_swap_and_takeover_appearance_cuts` | Swaps and takeovers are caught from the appearance | ✅ |
| `test_resolve_duplicates_falls_back_to_no_id_without_positive_alt` | Without a suitable candidate the extra box stays without a number | ✅ |

### Online tracking on the floor plane (`test_world_tracking.py`)

| Test | What it means | Result |
|---|---|---|
| `test_person_seen_by_two_cameras_has_one_id_from_the_first_frame` | A person seen by two cameras has one number from the first frame | ✅ |
| `test_person_seen_by_one_camera_gets_an_id_at_once` | A person seen by one camera gets a number at once | ✅ |
| `test_two_people_keep_separate_ids` | Two people keep separate numbers | ✅ |
| `test_seated_people_need_the_same_table` | Seated people need the same table | ✅ |
| `test_tracks_one_camera_showed_together_are_never_merged` | People seen together in a camera are not merged | ✅ |
| `test_a_seated_id_handed_to_a_walker_is_taken_back_at_once` | The number of a seated person that moves to a walker is taken back at once | ✅ |
| `test_a_seated_id_handed_to_someone_standing_in_front_is_released` | A number that moves to a person standing in front is released | ✅ |
| `test_a_person_who_stands_up_keeps_the_id` | A person who stands up keeps the number | ✅ |
| `test_ids_swapped_in_the_queue_are_given_back_after_it` | Numbers swapped in the queue are given back at the exit | ✅ |
| `test_a_swap_back_is_not_undone_when_the_other_one_has_left_too` | The give-back is not undone when the other person leaves too | ✅ |
| `test_a_leaver_swapped_onto_someone_still_inside_stays_in_the_queue` | A person swapped with someone still inside is handled correctly | ✅ |
| `test_people_still_in_the_queue_are_not_relabelled_from_their_look_inside` | People still in the queue are not renumbered | ✅ |
| `test_one_frame_shown_together_does_not_keep_one_person_apart` | Being seen together for a single frame does not separate the same person | ✅ |
| `test_tracks_shown_together_for_several_frames_stay_apart` | Tracks seen together for several frames stay apart | ✅ |
| `test_the_id_seen_in_more_camera_frames_survives_a_merge` | The number seen in more frames is kept | ✅ |
| `test_on_a_tie_a_merged_id_resolves_to_the_older_one` | On a tie the older number is kept | ✅ |
| `test_to_plane_rejects_behind_camera_and_singular_plane` | A point behind the camera and an invalid plane are rejected | ✅ |
| `test_queue_swap_still_recovers_after_track_merge` | A queue swap is still resolved after a track merge | ✅ |
