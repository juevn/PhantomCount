## 1. Direct question to an MLLM (baseline)

| model | prompt | greedy | 4 samples (T=0.7) | range |
|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct | cot | 390 | [125, 140, 690, 410] | 125-690 (sd 208) |
| Qwen2.5-VL-7B-Instruct | direct | 100 | [1023, 569, 104, 100] | 100-1023 (sd 369) |
| Molmo2-8B | cot | 55 | [79, 40, 115, 120] | 40-120 (sd 32) |
| Molmo2-8B | direct | 100 | [3, 60, 100, 100] | 3-100 (sd 38) |
| Qwen3.6-27B | cot | 92 | [130, 173, 79, 107] | 79-173 (sd 33) |
| Qwen3.6-27B | direct | 1 | [3, 2, 2, 2] | 1-3 (sd 1) |
| qwen3.8-27b | cot | 500 | [68, 183, 240, 2] | 2-500 (sd 172) |
| qwen3.8-27b | direct | 10 | [17, 0, 42, 0] | 0-42 (sd 15) |
| qwen3.8-27b | direct+thinking | None | [350, None, None, None] | 350-350 (sd 0) |
| Qwen3-VL-8B-Instruct | cot | 130 | [97, 425, 87, 95] | 87-425 (sd 130) |
| Qwen3-VL-8B-Instruct | direct | 1000 | [1000, 1000, 1000, 1157] | 1000-1157 (sd 63) |

## 2. Candidate generators (tiled zoom-in unless noted)

`own` = its candidates after pooling, `accepted` = of those, how many are in the final result (precision proxy), `coverage` = share of the final result that this generator proposed (recall proxy). No ground truth is used.

| generator | tile / zoom | raw count | sec | own | accepted | coverage |
|---|---|---|---|---|---|---|
| x1_rex_det80 | 80px x10.0 | 543 | 494.0 | 509 | 160 (31%) | 57% |
| x1_rex_det112 | 112px x7.0 | 416 | 269.0 | 380 | 151 (40%) | 54% |
| x1_rex_det160 | 160px x5.0 | 335 | 164.7 | 303 | 163 (54%) | 58% |
| x1_rex_det240 | 240px x4.0 | 151 | 59.7 | 132 | 102 (77%) | 36% |
| x1_qwen3vl | 256px x3.0 | 196 | 807.9 | 173 | 59 (34%) | 21% |
| x1_owlv2 | 160px x5.0 | 1532 | 25.0 | 1371 | 262 (19%) | 93% |
| x1_gdino_base | 160px x5.0 | 240 | 10.1 | 227 | 131 (58%) | 46% |
| x1_llmdet | 160px x5.0 | 60 | 20.9 | 60 | 11 (18%) | 4% |
| x1_mmgdino | 160px x5.0 | 4 | 20.6 | 4 | 0 (0%) | 0% |
| x1_molmo2_pt80 | 80px x10.0 | 636 | 998.6 | 538 | 247 (46%) | 88% |
| x1_molmo2_pt112 | 112px x7.0 | 447 | 545.8 | 397 | 235 (59%) | 83% |
| x1_molmo2_pt160 | 160px x5.0 | 326 | 329.9 | 294 | 219 (74%) | 78% |
| x1_molmo2_pt240 | 240px x4.0 | 241 | 295.2 | 207 | 159 (77%) | 56% |
| x1_rex_pt160 | 160px x5.0 | 337 | 113.5 | 308 | 179 (58%) | 63% |
| p1_circles_light | -px x4.0 | 541 | - | 464 | 197 (42%) | 70% |
| x1_rex_exemplar | 160px x5.0 | 538 | 319.5 | 499 | 172 (34%) | 61% |
| x1_rex_full (no zoom) | whole image x1 | 0 | 3.2 | - | - | - |
| x1_molmo2_full (no zoom) | whole image x1 | 53 | 25.8 | - | - | - |

## 3. Verifiers on the same candidate pool (1958 candidates)

| verifier | score >= 0.5 | of final, score >= 0.5 | of score >= 0.5, in final | sec |
|---|---|---|---|---|
| obj_st | 411 | 43% | 29% | 175.4 |
| obj_st_q38 | 120 | 32% | 74% | 105.9 |
| q25_mc | 187 | 44% | 66% | 97.5 |
| q25_yes | 131 | 31% | 66% | 76.7 |
| q36_mc | 1057 | 99% | 26% | 349.6 |
| q38_mc_c1.2 | 632 | 87% | 39% | 54.0 |
| q38_mc_c1.6 | 596 | 88% | 42% | 57.3 |
| q38_mc_c2.4 | 622 | 89% | 40% | 58.0 |
| q3vl_mc_c1.2 | 161 | 46% | 81% | 93.2 |
| q3vl_mc_c1.6 | 211 | 56% | 75% | 93.3 |
| q3vl_mc_c2.4 | 300 | 63% | 59% | 93.4 |
| siglip | 110 | 32% | 81% | 36.9 |

Same verifier, 3 crop contexts: accepted by any = 352, by all = 128 (sensitivity of a single yes/no decision to how the crop is cut).

## 4. Counting pipelines

| method | count | note |
|---|---|---|
| m2_qwen_full | **0** | Qwen2.5-VL grounding, whole image |
| m2_qwen_tile_verify | **34** | Qwen2.5-VL grounding on tiles + verify |
| m3_gdino_verify | **16** | Grounding DINO on tiles + Qwen2.5-VL verify (first plan) |
| d1_dense | **197** | self-distilled DINOv3 centre-ness heat-map (peaks); by threshold {'0.3': 263, '0.4': 226, '0.5': 197, '0.6': 178, '0.7': 158} |
| s1_selftrain | **184** | verifier consensus + SigLIP2 probe (self-training); by threshold {'0.3': 370, '0.4': 248, '0.5': 185, '0.6': 155, '0.7': 131} |
| f1_fusion | **282** | evidence fusion (final); by min. evidence {'2': 282, '3': 191, '4': 156, '5': 113}; without veto 470; leave-one-out {'without_point': 198, 'without_point_again': 211, 'without_detect': 272, 'without_verify': 273, 'without_dense': 274} |

## 5. Divide-and-count audit (no ground truth)

40 tiles of 128px, MLLM counts each tile (Qwen3-VL-8B-Instruct). Sum of tile answers = **265**.

| result | detections in tiles | Pearson r (per tile) | mean abs diff |
|---|---|---|---|
| f1_fusion | 282 | 0.923 | 2.33 |
| d1_dense | 197 | 0.88 | 3.3 |
| x1_molmo2_pt112 | 447 | 0.69 | 5.7 |

## 6. Latent class model (models as noisy raters, EM, no labels)

K = 9 classes by BIC. Definite baseballs: expected **163.9** +- 2.7 (95% CI [158.6, 169.2]). Ambiguous light balls: 197.6 candidates; Rogan-Gladen prevalence median 0.209 (range [0.0, 0.933]) -> estimate **205.3**, range [163.9, 348.2].

| rater | sensitivity | false-positive rate | implied prevalence in ambiguous class |
|---|---|---|---|
| point(Molmo2) | 0.875 | 0.248 | 0.884 |
| detect(Rex-Omni) | 0.814 | 0.286 | 0.753 |
| verify(Qwen3-VL) | 0.902 | 0.019 | 0.204 |
| Qwen2.5-VL | 0.729 | 0.031 | 0.087 |
| SigLIP2 | 0.601 | 0.007 | 0.0 |
| Qwen3.6-27B | 1.0 | 0.452 | - |
| dense(DINOv3) | 0.869 | 0.016 | 0.215 |
| matched filter | 0.802 | 0.179 | 0.933 |
| OWLv2 | 0.864 | 0.653 | - |
| GroundingDINO | 0.748 | 0.074 | 0.204 |
| Qwen3-VL ground | 0.371 | 0.064 | 0.0 |
| exemplar(Rex) | 0.8 | 0.181 | 0.346 |
| Hough circle | 0.771 | 0.13 | - |
| lightness | 0.829 | 0.226 | - |

## 7. Capture-recapture: baseballs that no model found

| population | observed | Chao N (lower bound) | coverage | size-stratified N | Lincoln-Petersen median (range) |
|---|---|---|---|---|---|
| definite | 163.9 | 198.6 | 0.825 | 185.2 | 147 ([139.4, 164.1]) |
| definite+ambiguous | 205.2 | 225.7 | 0.909 | 219.3 | 184 ([168.6, 201.1]) |

| size stratum (definite) | observed | unseen | coverage | mean captures |
|---|---|---|---|---|
| small (<13px) | 54.1 | 18.2 | 0.748 | 4.69 |
| medium | 53.1 | 1.5 | 0.973 | 6.86 |
| large | 56.7 | 1.6 | 0.972 | 6.69 |

## 8. Metamorphic test (original / h-flip / v-flip)

| model | counts | found in 3 / 2 / 1 views | accepted by final: 3 / 2 / 1 views |
|---|---|---|---|
| Rex-Omni | [335, 298, 351] | 158 / 121 / 255 | 0.88 / 0.215 / 0.239 |
| Molmo2 | [326, 329, 294] | 179 / 68 / 220 | 0.911 / 0.603 / 0.241 |

## 9. Robustness

Dense probe, bootstrap of the seed set (5 runs): [187, 192, 182, 195, 180], mean 187 +- 6.

Fusion count vs. settings (default: min evidence 2, verify 0.5, veto 0.5, colour percentile 5):

| setting | count |
|---|---|
| fuse_col0 | 351 |
| fuse_col20 | 250 |
| fuse_col5 | 282 |
| fuse_v2_t0.3 | 302 |
| fuse_v2_t0.5 | 282 |
| fuse_v2_t0.7 | 271 |
| fuse_v3_t0.3 | 205 |
| fuse_v3_t0.5 | 186 |
| fuse_v3_t0.7 | 174 |
| fuse_v4_t0.3 | 164 |
| fuse_v4_t0.5 | 147 |
| fuse_v4_t0.7 | 138 |
| fuse_veto0.3 | 261 |
| fuse_veto0.7 | 305 |
| fuse_veto2.0 | 328 |

Matched-filter template bank alone: 588 detections (self-calibrated threshold 0.71, 88 seeds).

## 10. Agreement rule (before calibration)

282 candidates (evidence fusion). Confidence tiers: certain (>=4 pieces of evidence) 156, probable (>=3) 191, possible (>=2) 282. Image: `f1_fusion.png`.

## 11. Phantom calibration (run_phantoms.sh)

16 spiked images, phantoms {'baseball': 460, 'blank': 291, 'decoy': 171}.

| quantity | value |
|---|---|
| natural objects: S / W | 149.1 / 128.9 |
| appearance-only bounds (Prop. 1) | [149.1, 278.0] |
| baseball share of W from context, lambda | 0.715 [0.589, 0.837] |
| **count, context instrument (Prop. 2)** | **241.2** [213.4, 268.0] |
| over kernel widths and binnings | 224.0 - 252.4 |
| over-identification test of the exclusion restriction | G = 17.48, dof 3, p = 0.0006 |
| count with the MLLM context sensor instead | 199.9 (over-id p = 0.5755) |
| completeness of pasted baseballs / blanks (visible >= 0.5) | 0.93 / 0.848 |
| count corrected for completeness | 266.8 [235.2, 298.5] |

Posterior of phantoms (appearance model fitted without their image):

| kind | n | mean P(baseball) | share called baseball |
|---|---|---|---|
| baseball | 460 | 0.909 | 0.924 |
| blank | 291 | 0.695 | 0.694 |
| decoy | 171 | 0.022 | 0.023 |

Synthetic piles (known composition): share called baseball

| object | n | context posterior |
|---|---|---|
| W in baseball pile | 26 | 1.0 |
| W in marble pile | 45 | 0.422 |
| S in baseball pile | 70 | 1.0 |
| O in marble pile | 51 | 0.0 |

### Synthetic scenes (12 scenes, truth 78-296)

| method | bias | MAE | mean relative error |
|---|---|---|---|
| agreement rule | +55.8 | 55.8 | 45% |
| divide-and-count audit | +18.2 | 23.3 | 20% |
| lower bound (N_S) | -72.8 | 72.8 | 42% |
| upper bound (N_S + N_W) | +54.8 | 54.8 | 44% |
| context instrument | +9.9 | 11.2 | 8% |
| context, size-stratified | +12.4 | 13.3 | 10% |
| size-stratified, lower end | +10.6 | 12.3 | 9% |
| size-stratified, upper end | +15.0 | 15.9 | 13% |
| context + completeness | +28.3 | 28.3 | 18% |
| MLLM context sensor | +22.0 | 22.0 | 14% |
| direct, Qwen2.5-VL-7B | -97.4 | 97.8 | 55% |
| direct, Qwen3-VL-8B | -74.9 | 78.9 | 39% |
| direct, Molmo2-8B | -71.1 | 75.8 | 38% |
| direct, Qwen3.8-27B | -167.1 | 167.1 | 95% |
| CountGD++, whole image | -170.4 | 170.4 | 98% |
| CountGD++, tiles | +130.8 | 130.8 | 93% |
| CountGD++, tiles + negatives | -42.5 | 49.7 | 28% |
| CountGD++, 192 px tiles + negatives | +5.9 | 34.2 | 22% |

Bounds contain the truth in 12 of 12 scenes.
Scene calibration curve `b * N`: leave-one-out MAE 8.6 (relative RMSE 8%); on the image 230.9 [194.8, 266.9]. Applied to the held-out-source scenes: MAE 35.4 (28%).
Scene calibration curve `b1 * N_S + b2 * lambda N_W`: leave-one-out MAE 8.6 (relative RMSE 7%); on the image 233.4 [199.9, 266.9]. Applied to the held-out-source scenes: MAE 35.3 (28%).

### Scenes built from source balls that no phantom was made from (4 scenes, truth 106-253)

| method | bias | MAE | mean relative error |
|---|---|---|---|
| agreement rule | +76.5 | 76.5 | 59% |
| divide-and-count audit | +2.0 | 24.5 | 17% |
| lower bound (N_S) | -52.9 | 52.9 | 25% |
| upper bound (N_S + N_W) | +74.8 | 74.8 | 58% |
| context instrument | +44.8 | 44.8 | 34% |
| context, size-stratified | +48.3 | 48.3 | 38% |
| size-stratified, lower end | +48.3 | 48.3 | 38% |
| size-stratified, upper end | +48.3 | 48.3 | 38% |
| context + completeness | +70.0 | 70.0 | 48% |
| MLLM context sensor | +47.4 | 47.4 | 32% |
| direct, Qwen2.5-VL-7B | -75.5 | 75.5 | 34% |
| direct, Qwen3-VL-8B | -75.5 | 75.5 | 34% |
| direct, Molmo2-8B | -75.5 | 75.5 | 34% |
| direct, Qwen3.8-27B | -160.5 | 160.5 | 89% |
| CountGD++, whole image | -172.0 | 172.0 | 98% |
| CountGD++, tiles | +110.2 | 110.2 | 85% |
| CountGD++, tiles + negatives | -28.2 | 28.2 | 20% |
| CountGD++, 192 px tiles + negatives | +15.8 | 20.2 | 17% |

Bounds contain the truth in 4 of 4 scenes.

### 2 x 2 source control (same layouts, seen / unseen source balls)

| baseball sources | other-ball sources | scenes | error of the context instrument | white marbles in marble piles: P(stitching), context posterior, counted share |
|---|---|---|---|---|
| seen | seen | 2 | +23% | 0.099, 0.266, 0.254 |
| seen | unseen | 2 | +47% | 0.235, 0.436, 0.475 |
| unseen | seen | 2 | +28% | 0.142, 0.294, 0.324 |
| unseen | unseen | 2 | +55% | 0.273, 0.478, 0.562 |

Background-only scene: agreement rule 2, context instrument 0.0.

### Stitching dose-response (verifier acceptance)

| edit | accepted |
|---|---|
| dose0 | 0.977 |
| dose0.33 | 0.969 |
| dose0.67 | 0.771 |
| dose1 | 0.244 |
| placebo | 0.985 |

### Standard addition applied to the raters (slope per added baseball)

| rater | slope | r | distinct answers |
|---|---|---|---|
| Molmo2-8B/direct | -4.75 | -0.35 | 3 |
| Molmo2-8B/cot | -0.0 | 0.0 | 1 |
| Qwen2.5-VL-7B-Instruct/direct | -0.0 | 0.0 | 1 |
| Qwen2.5-VL-7B-Instruct/cot | -2.24 | -0.11 | 10 |
| Qwen3-VL-8B-Instruct/direct | -0.0 | 0.0 | 1 |
| Qwen3-VL-8B-Instruct/cot | 3.53 | 0.21 | 10 |
| qwen3.8-27b/direct | -0.0 | 0.0 | 1 |
| qwen3.8-27b/cot | -4.07 | -0.18 | 15 |
| audit | 1.62 | 0.76 | 16 |
| agreement rule | 1.13 | 0.74 | 14 |

## 12. Appearance sensors on objects of known identity (ph13)

| sensor | AUC 7-10 px | AUC all | white marbles seen as stitched, seen sources | white marbles seen as stitched, unseen baseballs | white marbles seen as stitched, unseen other balls | white marbles seen as stitched, both unseen | white marbles seen as stitched, third set |
|---|---|---|---|---|---|---|---|
| crop x1.2, identity question (pipeline verifier) | 0.727 | 0.881 | 12% | 22% | 23% | 35% | 14% |
| crop x1.3, stitching question | 0.847 | 0.957 | 3% | 1% | 10% | 9% | 7% |
| surroundings hidden (r 1.05), identity question | 0.82 | 0.936 | 1% | 9% | 7% | 14% | 2% |
| surroundings hidden (r 1.05), stitching question | 0.91 | 0.968 | 2% | 1% | 8% | 11% | 1% |
| same, 448 px input | 0.893 | 0.962 | 1% | 2% | 8% | 9% | 1% |
| surroundings hidden (r 0.9), stitching question (ours) | 0.928 | 0.977 | 1% | 1% | 1% | 1% | 0% |
| same view and question, Qwen3.8-27B (robustness check, not used) | 0.957 | 0.988 | 0% | 0% | 0% | 0% | 0% |

## 13. Second calibration: object-only sensor as the appearance class (h3_instrument.py --appearance object)

Stitching seen on 119.2 of 278 objects; appearance-only bounds [119.2, 278.0]; context instrument pooled over sizes 178.6 [151.5, 205.8].

| size strata | count | counted at the nearest stratum's share | range left by unresolved balls |
|---|---|---|---|
| 2 | 199.1 | 199.1 | [199.1, 199.1] |
| 3 | 194.6 | 194.6 | [194.6, 194.6] |
| 4 | 230.1 | 219.8 | [176.7, 241.4] |
| 5 | 226.5 | 222.7 | [184.1, 236.3] |

Tag and probe (share of balls with stitched neighbours that show stitching, by size): {'0-11': {'tagged': [9, 0.107], 'other_context': [45, 0.033]}, '11-14': {'tagged': [15, 0.37], 'other_context': [43, 0.217]}, '14-17': {'tagged': [35, 0.759], 'other_context': [19, 0.316]}, '17-99': {'tagged': [39, 0.964], 'other_context': [8, 0.772]}}
Context of stitched balls, small vs large: {'n_stitched': 116, 'median_size': 16.3, 'tv_small_vs_large': 0.264, 'permutation_p': 0.0065, 'stitched_share_by_size': {'0-9': [20, 0.028], '9-11': [49, 0.075], '11-14': [71, 0.253], '14-17': [82, 0.573], '17-99': [56, 0.894]}}

### Mean relative error on synthetic scenes, by family

| family | scenes | first calibration | second calibration | second, size-stratified | bounds contain truth |
|---|---|---|---|---|---|
| seen | 12 | 8.0% | 4.2% | 6.1% | 12/12 |
| unseen | 4 | 33.5% | 2.3% | 1.4% | 4/4 |
| cross | 6 | 32.4% | 5.3% | 5.4% | 6/6 |
| dev_blind | 3 | 29.1% | 19.7% | 4.9% | 3/3 |
| dev_matched | 2 | 9.7% | 11.1% | 5.5% | 2/2 |
| dev_small | 4 | 24.0% | 9.1% | 15.0% | 4/4 |
| jpeg | 4 | 16.1% | 15.5% | 8.2% | 4/4 |
| test | 4 | 20.0% | 9.0% | 10.7% | 4/4 |
| test_blind | 2 | 8.8% | 32.3% | 19.1% | 2/2 |
| test_matched | 2 | 25.1% | 17.0% | 17.0% | 2/2 |
| test_small | 4 | 27.8% | 10.1% | 11.6% | 4/4 |

Prop. 3 (inflation 1/(1-eps)), first calibration: r = 0.899 over 43 scenes.

## Final answer

**230 baseballs** (size-stratified context estimate: N = N_resolved + sum of the posteriors of the unresolved balls; drawn are the 172 most probable objects of resolvable size (each counts 1) and all 69 objects under the resolution limit (each counts its posterior)); 116 stitching seen, 59 accepted from context, 66 unresolved (under the resolution limit). Range left by the unresolved balls: [176.7, 241.4]. Annotated image: `final_count.png`, boxes: `final_count.json`.
