# Signal pilot report (PILOT-SIGNALS.md)

Episodes 320, scenes 80, detections 3531, scored (crop, kind) 2004, instances 361 (227 true, 134 false), stops 261 (46 in failed episodes).

## D1. Discrimination (instance-level AUROC, scene-bootstrap 95% CI)

| Signal | AUROC | 95% CI | n |
|---|---|---|---|
| det_max_conf | 0.602 | 0.536-0.669 | 361 |
| det_mean_conf | 0.562 | 0.493-0.627 | 361 |
| det_count | 0.678 | 0.613-0.745 | 361 |
| det_view_bins | 0.646 | 0.584-0.709 | 361 |
| p_yes_t_max | 0.660 | 0.598-0.722 | 361 |
| p_yes_t_mean | 0.626 | 0.561-0.691 | 361 |
| p_target_t_max | 0.617 | 0.569-0.667 | 361 |
| p_target_t_mean | 0.640 | 0.577-0.702 | 361 |
| margin_t_max | 0.622 | 0.571-0.682 | 361 |
| margin_t_mean | 0.642 | 0.579-0.699 | 361 |
| p_yes_c_max | 0.649 | 0.593-0.704 | 361 |
| p_yes_c_mean | 0.576 | 0.512-0.640 | 361 |
| p_target_c_max | 0.638 | 0.578-0.703 | 361 |
| p_target_c_mean | 0.623 | 0.556-0.685 | 361 |
| margin_c_max | 0.640 | 0.573-0.701 | 361 |
| margin_c_mean | 0.624 | 0.559-0.687 | 361 |
| geom_size_dev | 0.724 | 0.659-0.789 | 361 |
| **combined (logistic, out of fold)** | **0.738** | 0.669-0.805 | 361 |

Per category (combined, out of fold):

- bed: AUROC 0.733 (42 true, 24 false)
- chair: AUROC 0.604 (54 true, 13 false)
- plant: AUROC 0.655 (47 true, 22 false)
- sofa: AUROC 0.755 (23 true, 53 false)
- toilet: AUROC 0.670 (43 true, 11 false)
- tv_monitor: AUROC 0.899 (18 true, 11 false)

**Rule 1** (combined AUROC 0.738): BETWEEN 0.70 and 0.80: decide with the user

## D2. Error dependence (best per-view VLM signal: p_yes_t; one random pair per instance)

| Pair type | label | Spearman rho | n pairs |
|---|---|---|---|
| a_det_vs_vlm_same_view | true | 0.463 | 691 |
| a_det_vs_vlm_same_view | false | 0.164 | 311 |
| c_same_robot_distinct_bins | true | 0.510 | 172 |
| c_same_robot_distinct_bins | false | 0.565 | 64 |
| d_different_robots | true | 0.492 | 27 |
| d_different_robots | false | 0.677 | 23 |
| b_same_robot_consecutive (detector conf) | true | 0.857 | 186 |
| b_same_robot_consecutive (detector conf) | false | 0.791 | 79 |

true instances: rho(c) - rho(d) = 0.018 (95% CI -0.315 to 0.392)

false instances: rho(c) - rho(d) = -0.113 (95% CI -0.433 to 0.264)

**Rule 2**: FAIL: no multi-robot-verification claim from this setting

## D3. Anatomy of stops

| Episode | goal | success | robot | step | stop instance | its category | label | other robot saw it | combined score |
|---|---|---|---|---|---|---|---|---|---|
| xWvSkKiWQpC.basis.glb/3 | plant | 1 | 1 | 39 | decorative plant_277 | decorative plant | True | True | 2.29 |
| xWvSkKiWQpC.basis.glb/1 | chair | 1 | 0 | 283 | chair_48 | chair | True | False | 1.57 |
| xWvSkKiWQpC.basis.glb/2 | plant | 1 | 0 | 43 | decorative plant_588 | decorative plant | True | False | 1.69 |
| MVVzj944atG.basis.glb/3 | plant | 1 | 0 | 49 | decorative plant_77 | decorative plant | True | True | 2.16 |
| MVVzj944atG.basis.glb/3 | plant | 1 | 1 | 49 | decorative plant_77 | decorative plant | True | True | 2.16 |
| MVVzj944atG.basis.glb/2 | bed | 1 | 0 | 32 | None | None | False | True | 0.12 |
| ixTj1aTMup2.basis.glb/3 | tv_monitor | 0 | 0 | 63 | door_238 | door | False | False | 1.37 |
| ixTj1aTMup2.basis.glb/0 | bed | 1 | 1 | 30 | None | None | False | True | 0.89 |
| ixTj1aTMup2.basis.glb/1 | plant | 1 | 0 | 83 | flowerpot_109 | flowerpot | True | False | 1.57 |
| 1UnKg1rAb8A.basis.glb/2 | bed | 1 | 1 | 59 | couch_88 | couch | False | True | 0.44 |
| 1UnKg1rAb8A.basis.glb/3 | tv_monitor | 1 | 0 | 80 | monitor_413 | monitor | True | False | 0.51 |
| 1UnKg1rAb8A.basis.glb/1 | toilet | 1 | 1 | 70 | toilet_129 | toilet | True | True | 1.46 |
| 1UnKg1rAb8A.basis.glb/0 | toilet | 1 | 1 | 104 | toilet_296 | toilet | True | True | 1.54 |
| Jfyvj3xn2aJ.basis.glb/3 | sofa | 1 | 0 | 109 | l-shaped sofa_1047 | l-shaped sofa | True | False | 1.92 |
| Jfyvj3xn2aJ.basis.glb/0 | bed | 1 | 0 | 49 | bed_525 | bed | True | False | -0.12 |
| Jfyvj3xn2aJ.basis.glb/2 | plant | 1 | 1 | 121 | decorative plant_427 | decorative plant | True | False | 1.77 |
| bHKTDQFJxTw.basis.glb/3 | toilet | 1 | 1 | 73 | toilet_316 | toilet | True | False | 1.52 |
| bHKTDQFJxTw.basis.glb/0 | chair | 1 | 0 | 112 | chair_378 | chair | True | False | 1.55 |
| bHKTDQFJxTw.basis.glb/2 | toilet | 1 | 1 | 94 | toilet_322 | toilet | True | False | 1.51 |
| VoVGtfYrpuQ.basis.glb/3 | bed | 1 | 0 | 99 | cushion_115 | cushion | False | False | -2.84 |
| VoVGtfYrpuQ.basis.glb/0 | sofa | 1 | 0 | 164 | None | None | False | False | 0.82 |
| VoVGtfYrpuQ.basis.glb/1 | chair | 0 | 0 | 455 | None | None | False | False | -4.24 |
| VoVGtfYrpuQ.basis.glb/2 | bed | 1 | 0 | 130 | bed_33 | bed | True | False | -0.32 |
| oEPjPNSPmzL.basis.glb/1 | plant | 1 | 0 | 190 | decorative plant_108 | decorative plant | True | False | 1.14 |
| oEPjPNSPmzL.basis.glb/2 | sofa | 1 | 1 | 171 | couch_8 | couch | False | False | 0.15 |
| oEPjPNSPmzL.basis.glb/3 | toilet | 1 | 1 | 120 | toilet_171 | toilet | True | False | 1.69 |
| oEPjPNSPmzL.basis.glb/0 | toilet | 0 | 1 | 120 | toilet_171 | toilet | True | False | 1.96 |
| HkseAnWCgqk.basis.glb/1 | sofa | 1 | 1 | 48 | None | None | False | True | 1.64 |
| HkseAnWCgqk.basis.glb/2 | chair | 1 | 0 | 72 | None | None | False | False | 2.13 |
| 3XYAD64HpDr.basis.glb/0 | chair | 1 | 1 | 54 | office chair_203 | office chair | True | True | 2.01 |
| 3XYAD64HpDr.basis.glb/2 | sofa | 1 | 1 | 53 | None | None | False | False | -0.17 |
| qk9eeNeR4vw.basis.glb/3 | tv_monitor | 0 | 0 | 221 | led tv_167 | led tv | False | False | 1.07 |
| qk9eeNeR4vw.basis.glb/1 | plant | 1 | 0 | 25 | decorative plant_115 | decorative plant | True | False | 1.84 |
| qk9eeNeR4vw.basis.glb/2 | plant | 1 | 0 | 35 | decorative plant_115 | decorative plant | True | False | 0.89 |
| qk9eeNeR4vw.basis.glb/0 | bed | 1 | 1 | 128 | bed_278 | bed | True | False | 0.98 |
| 5biL7VEkByM.basis.glb/2 | chair | 1 | 1 | 342 | chair_494 | chair | True | False | 0.84 |
| YY8rqV6L6rf.basis.glb/1 | toilet | 1 | 0 | 118 | toilet_140 | toilet | True | False | 1.22 |
| YY8rqV6L6rf.basis.glb/2 | sofa | 1 | 1 | 136 | couch_280 | couch | True | False | -1.15 |
| YY8rqV6L6rf.basis.glb/3 | chair | 1 | 0 | 144 | chair_415 | chair | True | False | 1.25 |
| YY8rqV6L6rf.basis.glb/0 | sofa | 1 | 1 | 73 | couch_280 | couch | True | False | -3.52 |
| GTV2Y73Sn5t.basis.glb/0 | chair | 1 | 0 | 182 | None | None | False | False | -0.22 |
| GTV2Y73Sn5t.basis.glb/1 | sofa | 1 | 1 | 371 | sofa_134 | sofa | True | False | 1.26 |
| GTV2Y73Sn5t.basis.glb/2 | tv_monitor | 1 | 0 | 213 | tv_751 | tv | True | False | 1.65 |
| gQgtJ9Stk5s.basis.glb/2 | chair | 1 | 1 | 52 | office chair_678 | office chair | True | True | 2.08 |
| gQgtJ9Stk5s.basis.glb/0 | bed | 1 | 0 | 42 | bed_637 | bed | True | False | 0.58 |
| gQgtJ9Stk5s.basis.glb/1 | tv_monitor | 1 | 0 | 153 | monitor_350 | monitor | True | False | -0.15 |
| gQgtJ9Stk5s.basis.glb/3 | plant | 1 | 1 | 100 | window_33 | window | False | False | 0.86 |
| XYyR54sxe6b.basis.glb/1 | chair | 1 | 0 | 211 | chair_136 | chair | True | False | 0.69 |
| XYyR54sxe6b.basis.glb/0 | sofa | 1 | 1 | 73 | curtain rail_72 | curtain rail | False | False | 0.74 |
| XYyR54sxe6b.basis.glb/2 | chair | 1 | 1 | 261 | chair_136 | chair | True | False | 0.38 |
| UuwwmrTsfBN.basis.glb/0 | chair | 1 | 1 | 106 | chair_151 | chair | True | False | 1.65 |
| UuwwmrTsfBN.basis.glb/2 | bed | 1 | 0 | 34 | bed_314 | bed | True | False | 1.77 |
| UuwwmrTsfBN.basis.glb/3 | toilet | 1 | 0 | 269 | toilet_791 | toilet | True | False | 1.42 |
| UuwwmrTsfBN.basis.glb/1 | plant | 1 | 0 | 229 | decorative plant_117 | decorative plant | True | False | -2.77 |
| oStKKWkQ1id.basis.glb/1 | sofa | 0 | 0 | 18 | pillow_15 | pillow | False | False | 0.94 |
| oStKKWkQ1id.basis.glb/3 | toilet | 1 | 1 | 212 | bidet_74 | bidet | True | False | -2.53 |
| oStKKWkQ1id.basis.glb/0 | toilet | 1 | 0 | 406 | toilet_411 | toilet | True | False | -0.27 |
| iLDo95ZbDJq.basis.glb/0 | toilet | 1 | 0 | 177 | toilet_459 | toilet | True | False | 0.18 |
| iLDo95ZbDJq.basis.glb/3 | toilet | 1 | 0 | 384 | toilet_74 | toilet | True | False | 0.39 |
| iLDo95ZbDJq.basis.glb/1 | plant | 0 | 0 | 44 | book_62 | book | False | True | 0.94 |
| 6imZUJGRUq4.basis.glb/0 | plant | 0 | 0 | 50 | mirror_272 | mirror | False | False | 0.82 |
| 6imZUJGRUq4.basis.glb/1 | sofa | 1 | 1 | 192 | pillow_143 | pillow | False | False | 0.85 |
| 6imZUJGRUq4.basis.glb/3 | bed | 1 | 0 | 22 | garage door railing_524 | garage door railing | False | True | 1.20 |
| 6imZUJGRUq4.basis.glb/2 | bed | 1 | 0 | 43 | None | None | False | True | 2.28 |
| zepmXAdrpjR.basis.glb/3 | tv_monitor | 1 | 1 | 169 | tv_471 | tv | True | False | 1.98 |
| zepmXAdrpjR.basis.glb/0 | bed | 1 | 0 | 135 | bed_211 | bed | True | False | 0.43 |
| zepmXAdrpjR.basis.glb/1 | bed | 1 | 0 | 146 | bed_147 | bed | True | False | 0.11 |
| zepmXAdrpjR.basis.glb/2 | chair | 1 | 1 | 298 | pillow_206 | pillow | False | False | 0.88 |
| RaYrxWt5pR1.basis.glb/3 | bed | 1 | 0 | 58 | bed_255 | bed | True | False | 1.30 |
| RaYrxWt5pR1.basis.glb/2 | bed | 1 | 1 | 52 | bed_255 | bed | True | False | 1.36 |
| RaYrxWt5pR1.basis.glb/0 | plant | 1 | 1 | 21 | flower_216 | flower | True | True | 1.71 |
| RaYrxWt5pR1.basis.glb/1 | tv_monitor | 1 | 0 | 65 | tv_191 | tv | True | False | 1.43 |
| kJxT5qssH4H.basis.glb/0 | bed | 1 | 0 | 72 | bed_48 | bed | True | True | 0.06 |
| kJxT5qssH4H.basis.glb/1 | bed | 1 | 1 | 54 | bed_48 | bed | True | False | 0.12 |
| kJxT5qssH4H.basis.glb/2 | sofa | 1 | 0 | 50 | couch_79 | couch | True | False | 0.38 |
| 226REUyJh2K.basis.glb/2 | chair | 1 | 1 | 140 | chair_141 | chair | True | False | 1.79 |
| 226REUyJh2K.basis.glb/1 | toilet | 0 | 1 | 363 | toilet_248 | toilet | True | False | -0.57 |
| 226REUyJh2K.basis.glb/0 | tv_monitor | 0 | 1 | 88 | couch_123 | couch | False | False | -3.85 |
| LcAd9dhvVwh.basis.glb/0 | bed | 1 | 1 | 42 | bed_699 | bed | True | False | 0.53 |
| LcAd9dhvVwh.basis.glb/1 | sofa | 1 | 1 | 309 | couch_246 | couch | True | False | -0.10 |
| LcAd9dhvVwh.basis.glb/2 | toilet | 1 | 1 | 39 | toilet_768 | toilet | True | False | 0.62 |
| dQrLTxHvLXU.basis.glb/3 | sofa | 1 | 1 | 95 | None | None | False | False | 1.24 |
| dQrLTxHvLXU.basis.glb/0 | bed | 1 | 1 | 40 | rack_264 | rack | False | False | 0.24 |
| dQrLTxHvLXU.basis.glb/1 | sofa | 1 | 1 | 31 | None | None | False | True | 1.06 |
| dQrLTxHvLXU.basis.glb/2 | plant | 1 | 0 | 51 | plant_393 | plant | True | False | -0.67 |
| Wo6kuutE9i7.basis.glb/0 | toilet | 1 | 1 | 91 | toilet_87 | toilet | True | False | 1.45 |
| Wo6kuutE9i7.basis.glb/2 | plant | 1 | 0 | 37 | flower vase_254 | flower vase | True | False | 0.10 |
| oPj9qMxrDEa.basis.glb/1 | plant | 1 | 0 | 76 | decorative plant_436 | decorative plant | True | False | 0.68 |
| oPj9qMxrDEa.basis.glb/2 | bed | 1 | 1 | 176 | bed_351 | bed | True | False | 1.38 |
| oPj9qMxrDEa.basis.glb/3 | plant | 1 | 0 | 74 | decorative plant_157 | decorative plant | True | False | 2.32 |
| oPj9qMxrDEa.basis.glb/0 | sofa | 1 | 0 | 147 | pillow_210 | pillow | False | False | 1.46 |
| HxmXPBbFCkH.basis.glb/1 | bed | 1 | 0 | 111 | bed_139 | bed | True | False | 0.49 |
| HxmXPBbFCkH.basis.glb/0 | bed | 1 | 0 | 42 | bed_75 | bed | True | False | 0.34 |
| HxmXPBbFCkH.basis.glb/3 | chair | 1 | 1 | 63 | None | None | False | False | 1.90 |
| HxmXPBbFCkH.basis.glb/2 | plant | 0 | 1 | 38 | bouquet_285 | bouquet | False | True | 1.42 |
| 5Kw4nGdqYtS.basis.glb/1 | chair | 1 | 1 | 31 | armchair_202 | armchair | True | True | 1.69 |
| 5Kw4nGdqYtS.basis.glb/0 | chair | 1 | 0 | 55 | armchair_202 | armchair | True | False | 1.27 |
| 5Kw4nGdqYtS.basis.glb/3 | chair | 1 | 1 | 66 | armchair_575 | armchair | True | False | 0.58 |
| 5Kw4nGdqYtS.basis.glb/2 | toilet | 1 | 0 | 100 | toilet_644 | toilet | True | True | 1.45 |
| vLpv2VX547B.basis.glb/3 | toilet | 1 | 1 | 159 | toilet_165 | toilet | True | False | 0.32 |
| vLpv2VX547B.basis.glb/2 | bed | 0 | 1 | 71 | table_504 | table | False | False | -2.60 |
| vLpv2VX547B.basis.glb/0 | chair | 1 | 0 | 121 | chair_69 | chair | True | False | 1.41 |
| 6HRFAUDqpTb.basis.glb/0 | plant | 1 | 1 | 40 | decorative plant_205 | decorative plant | True | True | 2.02 |
| 6HRFAUDqpTb.basis.glb/1 | toilet | 1 | 1 | 161 | toilet_464 | toilet | True | False | 1.37 |
| 6HRFAUDqpTb.basis.glb/3 | bed | 1 | 0 | 37 | bed_132 | bed | True | True | 0.97 |
| 6HRFAUDqpTb.basis.glb/2 | bed | 1 | 0 | 44 | bench_39 | bench | False | False | 0.22 |
| bB6nKqfsb1z.basis.glb/1 | bed | 1 | 1 | 333 | bed_194 | bed | True | False | 0.76 |
| bB6nKqfsb1z.basis.glb/2 | toilet | 1 | 0 | 210 | toilet_694 | toilet | True | False | 1.08 |
| bB6nKqfsb1z.basis.glb/3 | sofa | 1 | 0 | 368 | couch_134 | couch | True | False | 2.05 |
| HeSYRw7eMtG.basis.glb/0 | bed | 1 | 1 | 53 | None | None | False | False | 0.89 |
| HeSYRw7eMtG.basis.glb/1 | chair | 1 | 0 | 282 | office chair_91 | office chair | True | False | 1.42 |
| HeSYRw7eMtG.basis.glb/3 | tv_monitor | 1 | 0 | 56 | tv_799 | tv | True | False | 0.95 |
| HeSYRw7eMtG.basis.glb/2 | plant | 1 | 1 | 79 | flower_452 | flower | True | False | 3.04 |
| gmuS7Wgsbrx.basis.glb/2 | bed | 0 | 0 | 172 | sofa seat_373 | sofa seat | False | False | -4.01 |
| gmuS7Wgsbrx.basis.glb/0 | bed | 1 | 0 | 33 | bed_14 | bed | True | False | 2.01 |
| gmuS7Wgsbrx.basis.glb/1 | plant | 1 | 0 | 79 | flower vase_319 | flower vase | True | False | 1.22 |
| gmuS7Wgsbrx.basis.glb/3 | chair | 1 | 0 | 271 | desk chair_173 | desk chair | True | False | 2.48 |
| XfUxBGTFQQb.basis.glb/3 | tv_monitor | 1 | 1 | 43 | tv_237 | tv | True | False | 0.46 |
| XfUxBGTFQQb.basis.glb/1 | tv_monitor | 1 | 1 | 134 | tv_39 | tv | True | False | 0.90 |
| XfUxBGTFQQb.basis.glb/0 | toilet | 1 | 0 | 38 | toilet_268 | toilet | True | False | 0.71 |
| XfUxBGTFQQb.basis.glb/2 | sofa | 0 | 1 | 53 | sofa chair_26 | sofa chair | False | False | 0.67 |
| VSxVP19Cdyw.basis.glb/0 | toilet | 1 | 1 | 284 | toilet_66 | toilet | True | False | 0.69 |
| VSxVP19Cdyw.basis.glb/2 | chair | 1 | 1 | 90 | chair_183 | chair | True | False | 1.41 |
| VSxVP19Cdyw.basis.glb/3 | chair | 1 | 1 | 142 | chair_138 | chair | True | False | 0.51 |
| VSxVP19Cdyw.basis.glb/1 | sofa | 1 | 1 | 91 | sofa_160 | sofa | True | True | 1.85 |
| qZ4B7U6XE5Y.basis.glb/2 | chair | 0 | 0 | 129 | chair_507 | chair | True | False | 1.63 |
| qZ4B7U6XE5Y.basis.glb/3 | toilet | 1 | 1 | 40 | shower curtain_146 | shower curtain | False | False | 0.69 |
| qZ4B7U6XE5Y.basis.glb/0 | plant | 0 | 1 | 121 | mirror_466 | mirror | False | False | -0.50 |
| iigzG1rtanx.basis.glb/0 | chair | 1 | 1 | 34 | bar chair_463 | bar chair | True | False | 1.43 |
| iigzG1rtanx.basis.glb/3 | toilet | 1 | 1 | 221 | toilet_516 | toilet | True | False | 0.92 |
| iigzG1rtanx.basis.glb/1 | toilet | 1 | 0 | 151 | toilet_192 | toilet | True | False | 2.22 |
| iigzG1rtanx.basis.glb/2 | plant | 1 | 0 | 61 | flower vase_456 | flower vase | True | False | 0.66 |
| ACZZiU6BXLz.basis.glb/0 | toilet | 1 | 0 | 111 | toilet_563 | toilet | True | False | 1.32 |
| ACZZiU6BXLz.basis.glb/1 | chair | 1 | 1 | 47 | None | None | False | False | 2.04 |
| ACZZiU6BXLz.basis.glb/3 | plant | 1 | 1 | 48 | decorative plant_218 | decorative plant | True | False | 1.91 |
| ACZZiU6BXLz.basis.glb/2 | sofa | 1 | 0 | 60 | None | None | False | False | -0.67 |
| xgLmjqzoAzF.basis.glb/3 | bed | 1 | 1 | 150 | bed_586 | bed | True | False | 0.31 |
| xgLmjqzoAzF.basis.glb/0 | toilet | 1 | 1 | 283 | toilet_149 | toilet | True | False | 1.03 |
| xgLmjqzoAzF.basis.glb/1 | chair | 0 | 0 | 46 | stool_439 | stool | False | False | 1.23 |
| xgLmjqzoAzF.basis.glb/2 | toilet | 1 | 0 | 498 | toilet_702 | toilet | True | False | 0.64 |
| QN2dRqwd84J.basis.glb/3 | bed | 0 | 0 | 133 | vase_290 | vase | False | False | -1.77 |
| QN2dRqwd84J.basis.glb/2 | toilet | 0 | 1 | 270 | toilet_536 | toilet | True | False | -0.34 |
| QN2dRqwd84J.basis.glb/0 | tv_monitor | 1 | 1 | 218 | tv_507 | tv | True | False | 1.68 |
| QN2dRqwd84J.basis.glb/1 | plant | 1 | 1 | 119 | flower vase_289 | flower vase | True | True | 2.18 |
| j6fHrce9pHR.basis.glb/3 | plant | 1 | 0 | 113 | flower vase_71 | flower vase | True | False | 0.41 |
| j6fHrce9pHR.basis.glb/0 | bed | 0 | 0 | 51 | dresser_22 | dresser | False | False | -3.68 |
| j6fHrce9pHR.basis.glb/1 | tv_monitor | 1 | 1 | 108 | tv_334 | tv | True | True | 2.62 |
| j6fHrce9pHR.basis.glb/2 | chair | 1 | 0 | 50 | chair_107 | chair | True | False | 1.92 |
| 1xGrZPxG1Hz.basis.glb/2 | bed | 1 | 1 | 130 | None | None | False | False | -0.13 |
| 1xGrZPxG1Hz.basis.glb/3 | sofa | 1 | 0 | 290 | couch_29 | couch | True | False | 1.06 |
| 1xGrZPxG1Hz.basis.glb/1 | sofa | 1 | 1 | 83 | couch_29 | couch | True | False | -0.47 |
| 1xGrZPxG1Hz.basis.glb/0 | toilet | 1 | 0 | 111 | toilet_351 | toilet | True | False | 0.31 |
| PE6kVEtrxtj.basis.glb/3 | sofa | 0 | 0 | 35 | armchair_809 | armchair | False | False | -3.21 |
| fK2vEV32Lag.basis.glb/3 | tv_monitor | 1 | 1 | 81 | tv_21 | tv | True | True | 1.96 |
| fK2vEV32Lag.basis.glb/1 | sofa | 1 | 1 | 276 | handrail_311 | handrail | False | False | 0.34 |
| fK2vEV32Lag.basis.glb/2 | sofa | 1 | 0 | 294 | handrail_311 | handrail | False | False | 0.03 |
| X6Pct1msZv5.basis.glb/3 | plant | 1 | 1 | 90 | flowerpot_221 | flowerpot | True | False | 1.35 |
| nACV8wLu1u5.basis.glb/1 | chair | 1 | 1 | 105 | chair_230 | chair | True | False | 2.26 |
| nACV8wLu1u5.basis.glb/3 | chair | 1 | 1 | 61 | chair_230 | chair | True | False | 2.19 |
| nACV8wLu1u5.basis.glb/0 | plant | 1 | 0 | 86 | plant_232 | plant | True | False | 0.45 |
| NEVASPhcrxR.basis.glb/1 | chair | 1 | 0 | 124 | chair_872 | chair | True | False | 2.23 |
| NEVASPhcrxR.basis.glb/0 | plant | 1 | 0 | 92 | decorative plant_390 | decorative plant | True | False | -0.07 |
| NEVASPhcrxR.basis.glb/3 | bed | 1 | 1 | 347 | massage bed_177 | massage bed | True | False | -0.73 |
| NEVASPhcrxR.basis.glb/2 | bed | 1 | 1 | 421 | massage bed_177 | massage bed | True | False | -0.57 |
| 741Fdj7NLF9.basis.glb/0 | bed | 1 | 1 | 74 | bed_196 | bed | True | False | 0.73 |
| 741Fdj7NLF9.basis.glb/3 | chair | 1 | 1 | 341 | chair_223 | chair | True | False | 1.04 |
| 741Fdj7NLF9.basis.glb/2 | bed | 1 | 1 | 57 | bed_196 | bed | True | False | 0.18 |
| vDfkYo5VqEQ.basis.glb/3 | tv_monitor | 1 | 0 | 91 | tv_25 | tv | True | False | 1.96 |
| vDfkYo5VqEQ.basis.glb/1 | tv_monitor | 1 | 0 | 59 | tv_25 | tv | True | False | 1.93 |
| vDfkYo5VqEQ.basis.glb/2 | toilet | 1 | 1 | 37 | toilet_252 | toilet | True | True | 0.77 |
| vDfkYo5VqEQ.basis.glb/0 | tv_monitor | 0 | 1 | 98 | tv_25 | tv | True | False | 1.77 |
| DoSbsoo4EAg.basis.glb/3 | toilet | 1 | 1 | 32 | toilet_1 | toilet | True | True | 2.57 |
| DoSbsoo4EAg.basis.glb/2 | sofa | 1 | 1 | 110 | cushion_218 | cushion | False | False | 0.12 |
| bdp1XNEdvmW.basis.glb/1 | toilet | 1 | 1 | 53 | toilet_330 | toilet | True | False | 0.28 |
| bdp1XNEdvmW.basis.glb/2 | chair | 0 | 0 | 96 | chair_272 | chair | True | False | 0.38 |
| bdp1XNEdvmW.basis.glb/3 | chair | 0 | 1 | 115 | chair_272 | chair | True | False | 0.14 |
| bdp1XNEdvmW.basis.glb/0 | tv_monitor | 0 | 0 | 26 | None | None | False | False | -1.64 |
| H8rQCnvBgo6.basis.glb/1 | toilet | 1 | 1 | 129 | toilet_211 | toilet | True | False | 0.37 |
| H8rQCnvBgo6.basis.glb/3 | bed | 1 | 0 | 51 | bed_121 | bed | True | False | 0.68 |
| H8rQCnvBgo6.basis.glb/2 | sofa | 1 | 0 | 159 | pillow_25 | pillow | False | False | 0.13 |
| g8Xrdbe9fir.basis.glb/2 | bed | 1 | 0 | 119 | None | None | False | False | 0.49 |
| g8Xrdbe9fir.basis.glb/0 | sofa | 1 | 1 | 31 | None | None | False | False | 1.18 |
| ZNanfzgCdm3.basis.glb/3 | bed | 1 | 1 | 173 | bed_209 | bed | True | False | 0.66 |
| ZNanfzgCdm3.basis.glb/1 | bed | 1 | 0 | 27 | bed_381 | bed | True | False | 1.05 |
| ZNanfzgCdm3.basis.glb/0 | bed | 1 | 1 | 212 | bed_209 | bed | True | False | 0.46 |
| ZNanfzgCdm3.basis.glb/2 | toilet | 1 | 1 | 150 | toilet_101 | toilet | True | False | 0.89 |
| U3oQjwTuMX8.basis.glb/0 | tv_monitor | 1 | 1 | 33 | tv_218 | tv | True | True | 1.39 |
| U3oQjwTuMX8.basis.glb/2 | plant | 0 | 0 | 23 | flowerpot_578 | flowerpot | False | True | 1.25 |
| U3oQjwTuMX8.basis.glb/3 | toilet | 1 | 0 | 148 | toilet_190 | toilet | True | False | 1.42 |
| U3oQjwTuMX8.basis.glb/1 | chair | 1 | 0 | 105 | desk chair_328 | desk chair | True | False | 0.74 |
| qz3829g1Lzf.basis.glb/1 | bed | 0 | 0 | 257 | None | None | False | False | -1.54 |
| qz3829g1Lzf.basis.glb/3 | chair | 1 | 0 | 139 | None | None | False | False | 2.23 |
| qz3829g1Lzf.basis.glb/0 | sofa | 1 | 1 | 89 | None | None | False | False | 1.35 |
| h6nwVLpAKQz.basis.glb/0 | toilet | 1 | 1 | 94 | towel_37 | towel | False | False | 1.65 |
| h6nwVLpAKQz.basis.glb/3 | chair | 1 | 0 | 48 | chair_136 | chair | True | False | 1.77 |
| h6nwVLpAKQz.basis.glb/1 | chair | 1 | 1 | 162 | chair_136 | chair | True | False | 1.81 |
| h6nwVLpAKQz.basis.glb/2 | tv_monitor | 1 | 1 | 195 | tv_94 | tv | True | False | 0.92 |
| FRQ75PjD278.basis.glb/0 | chair | 1 | 1 | 187 | chair_232 | chair | True | False | 1.40 |
| FRQ75PjD278.basis.glb/1 | bed | 1 | 0 | 45 | bed_153 | bed | True | False | 0.05 |
| FRQ75PjD278.basis.glb/3 | bed | 1 | 1 | 112 | bed_153 | bed | True | False | -0.18 |
| yHLr6bvWsVm.basis.glb/0 | plant | 1 | 1 | 43 | flower vase_139 | flower vase | True | False | 0.16 |
| yHLr6bvWsVm.basis.glb/2 | bed | 1 | 1 | 84 | bed_252 | bed | True | False | 1.67 |
| S7uMvxjBVZq.basis.glb/3 | plant | 1 | 1 | 158 | plant_61 | plant | True | False | 1.11 |
| S7uMvxjBVZq.basis.glb/2 | sofa | 0 | 0 | 83 | armchair_126 | armchair | False | False | 1.22 |
| S7uMvxjBVZq.basis.glb/0 | plant | 1 | 1 | 59 | plant_245 | plant | True | False | 0.50 |
| S7uMvxjBVZq.basis.glb/1 | plant | 1 | 0 | 63 | plant_193 | plant | True | True | 2.25 |
| kA2nG18hCAr.basis.glb/3 | toilet | 1 | 1 | 88 | toilet_277 | toilet | True | False | 0.14 |
| kA2nG18hCAr.basis.glb/0 | chair | 1 | 0 | 99 | door_117 | door | False | False | 0.16 |
| kA2nG18hCAr.basis.glb/2 | toilet | 1 | 1 | 89 | toilet_926 | toilet | True | False | 1.52 |
| 2Pc8W48bu21.basis.glb/3 | sofa | 1 | 0 | 130 | None | None | False | False | 1.46 |
| 2Pc8W48bu21.basis.glb/1 | plant | 1 | 0 | 370 | plant_87 | plant | True | False | -0.44 |
| 2Pc8W48bu21.basis.glb/0 | bed | 1 | 1 | 81 | bed_178 | bed | True | False | 1.05 |
| PPTLa8SkUfo.basis.glb/3 | bed | 0 | 0 | 78 | couch_542 | couch | False | False | 0.41 |
| PPTLa8SkUfo.basis.glb/2 | sofa | 0 | 1 | 26 | sofa chair_911 | sofa chair | False | True | -2.12 |
| fxbzYAGkrtm.basis.glb/3 | bed | 1 | 0 | 33 | bed_267 | bed | True | True | 1.34 |
| fxbzYAGkrtm.basis.glb/1 | sofa | 1 | 0 | 53 | couch_187 | couch | True | False | 1.45 |
| fxbzYAGkrtm.basis.glb/2 | toilet | 1 | 1 | 184 | toilet_93 | toilet | True | False | 0.56 |
| YMNvYDhK8mB.basis.glb/3 | chair | 1 | 0 | 31 | chair_473 | chair | True | True | 2.00 |
| YMNvYDhK8mB.basis.glb/0 | chair | 1 | 0 | 26 | chair_19 | chair | True | False | 1.48 |
| YMNvYDhK8mB.basis.glb/1 | tv_monitor | 0 | 0 | 231 | door_351 | door | False | False | -1.07 |
| YMNvYDhK8mB.basis.glb/2 | plant | 0 | 1 | 34 | None | None | False | False | 0.28 |
| NGyoyh91xXJ.basis.glb/1 | chair | 1 | 1 | 104 | chair_101 | chair | True | False | 0.78 |
| NGyoyh91xXJ.basis.glb/0 | chair | 1 | 0 | 48 | chair_102 | chair | True | False | 0.90 |
| NGyoyh91xXJ.basis.glb/3 | plant | 0 | 0 | 84 | None | None | False | False | -1.73 |
| NGyoyh91xXJ.basis.glb/2 | chair | 1 | 1 | 206 | chair_103 | chair | True | False | 0.52 |
| 92vYG1q49FY.basis.glb/1 | bed | 0 | 0 | 6 | sofa_14 | sofa | False | False | -0.11 |
| 92vYG1q49FY.basis.glb/3 | toilet | 1 | 0 | 299 | toilet_890 | toilet | True | False | 1.86 |
| 92vYG1q49FY.basis.glb/2 | chair | 1 | 1 | 133 | chair_27 | chair | True | False | 1.20 |
| wsAYBFtQaL7.basis.glb/1 | plant | 1 | 0 | 112 | flower stand_274 | flower stand | True | False | 2.20 |
| wsAYBFtQaL7.basis.glb/2 | chair | 1 | 1 | 102 | chair_272 | chair | True | False | 2.21 |
| wsAYBFtQaL7.basis.glb/0 | chair | 1 | 1 | 62 | chair_541 | chair | True | False | 1.15 |
| DqJKU7YU7dA.basis.glb/0 | plant | 1 | 0 | 40 | decorative plant_306 | decorative plant | True | False | 1.85 |
| DqJKU7YU7dA.basis.glb/1 | bed | 1 | 0 | 37 | bed_832 | bed | True | False | 0.96 |
| DqJKU7YU7dA.basis.glb/3 | chair | 1 | 1 | 219 | office chair_585 | office chair | True | False | 1.43 |
| DqJKU7YU7dA.basis.glb/2 | chair | 1 | 1 | 41 | office chair_585 | office chair | True | True | 2.10 |
| ceJTwFNjqCt.basis.glb/1 | tv_monitor | 0 | 1 | 275 | poster_243 | poster | False | False | -1.52 |
| ceJTwFNjqCt.basis.glb/2 | chair | 1 | 1 | 214 | chair_218 | chair | True | False | 1.35 |
| ceJTwFNjqCt.basis.glb/3 | tv_monitor | 0 | 0 | 38 | poster_276 | poster | False | False | -1.53 |
| ceJTwFNjqCt.basis.glb/0 | tv_monitor | 0 | 1 | 29 | poster_243 | poster | False | True | -1.80 |
| JNiWU5TZLtt.basis.glb/0 | sofa | 0 | 0 | 72 | armchair_67 | armchair | False | False | -0.88 |
| JNiWU5TZLtt.basis.glb/3 | plant | 1 | 1 | 95 | plant_99 | plant | True | False | 1.64 |
| JNiWU5TZLtt.basis.glb/2 | sofa | 0 | 0 | 95 | chair_439 | chair | False | False | -2.73 |
| gQ3xxshDiCz.basis.glb/1 | plant | 1 | 0 | 48 | shelf_343 | shelf | False | False | 1.33 |
| gQ3xxshDiCz.basis.glb/3 | chair | 0 | 1 | 67 | bar chair_156 | bar chair | True | False | 0.11 |
| b3WpMbPFB6q.basis.glb/3 | plant | 0 | 1 | 31 | chair_619 | chair | False | False | -2.87 |
| b3WpMbPFB6q.basis.glb/1 | chair | 1 | 1 | 26 | chair_662 | chair | True | False | 0.99 |
| b3WpMbPFB6q.basis.glb/0 | tv_monitor | 1 | 1 | 122 | tv_193 | tv | True | False | 2.02 |
| WhNyDTnd9g5.basis.glb/0 | plant | 0 | 0 | 63 | plant_397 | plant | True | True | 2.30 |
| WhNyDTnd9g5.basis.glb/2 | sofa | 0 | 1 | 12 | armchair_398 | armchair | False | True | -2.98 |
| WhNyDTnd9g5.basis.glb/3 | chair | 1 | 0 | 73 | blanket_362 | blanket | False | False | 1.53 |
| WhNyDTnd9g5.basis.glb/1 | toilet | 0 | 0 | 260 | sink_248 | sink | False | False | 1.56 |
| u9rPN5cHWBg.basis.glb/1 | toilet | 1 | 0 | 139 | toilet_240 | toilet | True | False | 1.32 |
| u9rPN5cHWBg.basis.glb/2 | chair | 1 | 1 | 96 | chair_99 | chair | True | False | 0.43 |
| u9rPN5cHWBg.basis.glb/3 | sofa | 0 | 1 | 20 | None | None | False | False | -4.22 |
| u9rPN5cHWBg.basis.glb/0 | chair | 1 | 1 | 151 | desk_1048 | desk | False | True | -0.00 |
| j2EJhFEQGCL.basis.glb/0 | chair | 1 | 0 | 160 | chair_334 | chair | True | False | 1.27 |
| j2EJhFEQGCL.basis.glb/3 | bed | 0 | 1 | 433 | blanket_217 | blanket | False | False | -2.59 |
| j2EJhFEQGCL.basis.glb/2 | sofa | 0 | 1 | 96 | None | None | False | False | 0.47 |
| GGBvSFddQgs.basis.glb/0 | sofa | 1 | 0 | 140 | blanket_345 | blanket | ? | None | nan |
| GGBvSFddQgs.basis.glb/1 | chair | 1 | 1 | 139 | desk chair_489 | desk chair | True | False | 1.72 |
| GGBvSFddQgs.basis.glb/3 | sofa | 1 | 0 | 112 | sofa set_334 | sofa set | True | False | 2.11 |

Operating curve over stop-triggering candidates (out-of-fold combined score; reject below threshold):

| threshold quantile | wrong-stop candidates caught | successful-stop candidates lost |
|---|---|---|
| 0.05 | 0.22 (46) | 0.01 (214) |
| 0.10 | 0.46 (46) | 0.02 (214) |
| 0.20 | 0.57 (46) | 0.12 (214) |
| 0.30 | 0.63 (46) | 0.23 (214) |

## D4. Overlap

- instances seen by both robots: 0.14 (50/361)
- stop-triggering candidates seen by both robots: 0.15 (260)
- true instances seen by both: 0.12
- false instances seen by both: 0.17

## D5. Label check (semantic instance label vs view-point on_target label)

- instances with a semantic match: 318/361; agreement with on_target: 0.70
  - xWvSkKiWQpC.basis.glb/3 plant: instance decoration_251 (decoration), semantic False, on_target True, 2 detections
  - xWvSkKiWQpC.basis.glb/3 plant: instance shelf_249 (shelf), semantic False, on_target True, 7 detections
  - xWvSkKiWQpC.basis.glb/1 chair: instance chair_338 (chair), semantic True, on_target False, 1 detections
  - ixTj1aTMup2.basis.glb/3 tv_monitor: instance door_238 (door), semantic False, on_target True, 8 detections
  - 1UnKg1rAb8A.basis.glb/1 toilet: instance toilet_129 (toilet), semantic True, on_target False, 14 detections
  - 1UnKg1rAb8A.basis.glb/0 toilet: instance toilet_296 (toilet), semantic True, on_target False, 28 detections
  - Jfyvj3xn2aJ.basis.glb/3 sofa: instance l-shaped sofa_1047 (l-shaped sofa), semantic True, on_target False, 16 detections
  - Jfyvj3xn2aJ.basis.glb/0 bed: instance bed_496 (bed), semantic True, on_target False, 2 detections
  - bHKTDQFJxTw.basis.glb/3 toilet: instance toilet_316 (toilet), semantic True, on_target False, 17 detections
  - bHKTDQFJxTw.basis.glb/3 toilet: instance toilet_322 (toilet), semantic True, on_target False, 4 detections
  - bHKTDQFJxTw.basis.glb/2 toilet: instance toilet_316 (toilet), semantic True, on_target False, 14 detections
  - bHKTDQFJxTw.basis.glb/2 toilet: instance toilet_322 (toilet), semantic True, on_target False, 16 detections
  - VoVGtfYrpuQ.basis.glb/3 bed: instance cushion_115 (cushion), semantic False, on_target True, 1 detections
  - HkseAnWCgqk.basis.glb/1 sofa: instance door_205 (door), semantic False, on_target True, 1 detections
  - HkseAnWCgqk.basis.glb/1 sofa: instance kitchen counter_365 (kitchen counter), semantic False, on_target True, 2 detections
  - YY8rqV6L6rf.basis.glb/3 chair: instance chair_415 (chair), semantic True, on_target False, 6 detections
  - gQgtJ9Stk5s.basis.glb/0 bed: instance bed_639 (bed), semantic True, on_target False, 4 detections
  - gQgtJ9Stk5s.basis.glb/3 plant: instance picture_176 (picture), semantic False, on_target True, 1 detections
  - gQgtJ9Stk5s.basis.glb/3 plant: instance window_33 (window), semantic False, on_target True, 2 detections
  - XYyR54sxe6b.basis.glb/0 sofa: instance curtain rail_72 (curtain rail), semantic False, on_target True, 11 detections
  - UuwwmrTsfBN.basis.glb/2 bed: instance bed_240 (bed), semantic True, on_target False, 10 detections
  - UuwwmrTsfBN.basis.glb/3 toilet: instance toilet_791 (toilet), semantic True, on_target False, 15 detections
  - oStKKWkQ1id.basis.glb/3 toilet: instance toilet_76 (toilet), semantic True, on_target False, 1 detections
  - oStKKWkQ1id.basis.glb/3 toilet: instance bidet_74 (bidet), semantic True, on_target False, 2 detections
  - iLDo95ZbDJq.basis.glb/0 toilet: instance toilet_459 (toilet), semantic True, on_target False, 9 detections
  - iLDo95ZbDJq.basis.glb/3 toilet: instance basket_77 (basket), semantic False, on_target True, 1 detections
  - 6imZUJGRUq4.basis.glb/0 plant: instance mirror_272 (mirror), semantic False, on_target True, 3 detections
  - 6imZUJGRUq4.basis.glb/1 sofa: instance pillow_143 (pillow), semantic False, on_target True, 22 detections
  - 6imZUJGRUq4.basis.glb/3 bed: instance garage door railing_524 (garage door railing), semantic False, on_target True, 7 detections
  - zepmXAdrpjR.basis.glb/2 chair: instance pillow_206 (pillow), semantic False, on_target True, 5 detections
- goal position vs semantic box centre, median per episode: median 0.575 m, max 1.312 m

## Notes and deviations

- 0 episode(s) without a usable semantic scene: labelled by goal view points (preregistered fallback)
- Size consistency uses the annotated goal-object boxes of the other scenes in the run (PILOT-SIGNALS 4.4).
- D2 (b), consecutive frames, uses the detector confidence: VLM crops are kept once per viewpoint bin, so consecutive frames have no VLM score.
