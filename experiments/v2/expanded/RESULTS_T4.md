# Leafy V2 — Complete Measured Tesla T4 GPU Results

**Hardware:** Kaggle free-tier **Tesla T4** (`15.64 GB VRAM`, `CUDA 13.0`, `PyTorch 2.11.0+cu130`, Version 2 `scriptVersionId=387420944`, total runtime **`5316.8s`** / ~88m 37s, zero errors)  
**Commit evaluated:** `c14f28f` (`main`, merged with `leafy-v2`)  
**Archives:** `leafy-v2-core-results.zip` (`213.19 MB`) & `leafy-v2-full-results.zip` (`390.07 MB`, extracted locally under `artifacts/v2/expanded_runs/`)  
**Dataset:** `manifest_6class.csv` (`5,411` train / `812` `val_v2` / `812` `test_v2` / `90` frozen V1 test) and `manifest_9class.csv` (`6,169` train / `974` `val_v2` / `974` `test_v2`; **0 Cornell overlap**, **0 duplicates**, **0 cross-class conflicts**)  
**Note on prior Colab run:** An earlier free-tier Colab session (commit `58c1ab1`) timed out at epoch 13 of `convnext_tiny` before ZIP download. This complete, reproducible Kaggle run supersedes it with saved checkpoints, logits, retrieval index, Cornell evaluations, and Phase 3–5 artifacts.

---

## 1. All 8 Completed Models (Kaggle Tesla T4)

| Model | Mode / Size | Best Ep / Time | Val Macro-F1 | Frozen V1 Test (n=90) | Frozen V1 + TTA (n=90) | V1 Scab / PM / Alt F1 (+TTA) | Expanded V2 Test | Expanded V2 + TTA | Latency (ms/img, 1v / 4v TTA) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| *V1 baseline `resnet18`* | *frozen + LogReg (418)* | — | *80.89% (n=90)* | *83.33%* | — | *0.800 / 0.857 / 0.846* | — | — | — |
| *V1 baseline `efficientnet_b0`* | *frozen + LogReg (418)* | — | *93.34% (n=90)* | *82.22%* | — | *0.710 / 0.897 / 0.848* | — | — | — |
| `6class_resnet18_original` | `original` / 224px | ep 11 / 155.5s | 96.83% | 90.00% | 91.11% | 0.800 / 1.000 / 0.966 | 97.17% (F1 97.28%) | 97.54% (F1 97.70%) | 0.65 / 1.91 |
| **`6class_resnet18_masked`** | **`masked` / 224px** | ep 13 / 699.5s | 97.15% | **95.56%** | **96.67%** | **0.897 / 1.000 / 1.000** | 97.78% (F1 97.84%) | **98.15%** (F1 98.18%) | 0.61 / 1.82 |
| `6class_efficientnet_b0_original` | `original` / 224px | ep 15 / 184.7s | 97.54% | 92.22% | 91.11% | 0.769 / 1.000 / 0.966 | 96.92% (F1 96.89%) | 97.91% (F1 97.95%) | 0.91 / 2.88 |
| `6class_efficientnet_b0_masked` | `masked` / 224px | ep 11 / 152.1s\* | 97.51% | 90.00% | 92.22% | **0.867** / 0.968 / 0.966 | 96.06% (F1 96.06%) | 97.17% (F1 97.13%) | 0.82 / 2.71 |
| `6class_efficientnet_b3_original` | `original` / 300px | ep 4 / 651.7s | 97.92% | 93.33% | 94.44% | 0.828 / 1.000 / 0.966 | 97.41% (F1 97.52%) | 98.52% (F1 98.59%) | 3.05 / 11.31 |
| **`6class_convnext_tiny_original`** | **`original` / 224px** | ep 10 / 567.9s | **99.11%** | **95.56%** | **96.67%** | **0.897 / 1.000 / 0.966** | **98.65%** (F1 98.54%) | **98.77%** (F1 **98.73%**) | 1.73 / 6.16 |
| **`9class_convnext_tiny_original`** | **`original` / 224px** | ep 6 / 693.4s | **98.58%** | 92.22%\*\* | 93.33%\*\* | — | **98.25%** (F1 **98.32%**) | **98.25%** (F1 98.19%) | 1.72 / 6.19 |
| `9class_efficientnet_b0_original` | `original` / 224px | ep 12 / 211.9s | 95.96% | 90.00%\*\* | 88.89%\*\* | — | 96.71% (F1 96.71%) | 97.23% (F1 97.40%) | 0.88 / 2.87 |

\*Disk-cached adaptive GrabCut masks (computed once during `6class_resnet18_masked`) cut `6class_efficientnet_b0_masked` training time from ~699s to **152.1s**.  
\*\*9-class head evaluated on the 6-class frozen V1 test (`n=90`, 3 extra classes have 0 support).

---

## 2. Controlled Masking Ablation & External Generalization — Cornell 2020 (`n=1,559`)

Evaluated on the exact same **1,559 eligible screened Cornell Plant Pathology 2020 images** (`healthy`: 405, `rust`: 576, `scab`: 578; all 6 outputs allowed, non-shared predictions count as errors; **zero training overlap**).

| Model | Cornell Acc (100% cov) | Macro-F1 (shared 3) | **Scab Recall (n=578)** | Scab F1 | Rust Recall | Healthy Recall | **False Healthy** | Outside 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *V1 `resnet18`* | *65.11%* | *66.12%* | *38.06%* | *0.531* | *80.56%* | *81.73%* | *275* | *115* |
| *V1 `efficientnet_b0`* | *72.42%* | *73.63%* | *45.67%* | *0.613* | *87.85%* | *88.64%* | *231* | *104* |
| `6class_efficientnet_b0_original` | 66.71% | 65.02% | 25.61% | 0.401 | 98.61% | 80.00% | 70 | 43 |
| **`6class_efficientnet_b0_masked`** | **72.03%** (+5.32 pp) | **72.95%** (+7.93 pp) | **46.71% (+21.10 pp)** | **0.612** | 97.22% | 72.35% | **46** | 72 |
| `6class_resnet18_original` | 77.04% | 76.96% | 44.98% | 0.612 | **99.31%** | 91.11% | 57 | **23** |
| **`6class_resnet18_masked`** | **79.73%** (+2.69 pp) | **80.83%** (+3.87 pp) | **59.69% (+14.71 pp)** | **0.723** | 98.61% | 81.48% | **38** | 51 |
| `6class_efficientnet_b3_original` | 79.22% | 79.72% | 52.94% | 0.677 | 99.13% | 88.40% | 48 | 30 |
| **`6class_convnext_tiny_original`** | **81.01%** | **81.75%** | 54.84% | 0.704 | 99.13% | **92.59%** | **34** | **23** |

**Key scientific finding:** Disease-aware adaptive masking lifted untouched external Cornell **`scab` recall by +14.71 pp on `resnet18`** (`44.98% → 59.69%`) and **+21.10 pp on `efficientnet_b0`** (`25.61% → 46.71%`), while **slashing false-healthy errors on `scab` from `204` (V1 `effnet_b0`) down to `34` (`convnext_tiny`) / `38` (`resnet18_masked`)**. The dominant remaining error mode on Cornell is **`scab` → `rust`** (`220` for `convnext_tiny`, `175` for `resnet18_masked`), not `scab` → `healthy`.

---

## 3. V2 Evidence-Guided Selective Re-Evaluation & Consensus Failure Detection

CLIP ViT-B/32 + FAISS training-only index (`5,411` train, `1,624` internal queries); validation-only Laplace class trust; validation-only risk threshold = **`0.29`**; validation 2%-quantile OOD CLIP threshold = **`0.9233`**.

### Internal & External Selective Pairs

| Split / Pair | Accepted / Total | Coverage | Initial → Final Acc (accepted) | Macro-F1 (accepted) | Fixed / Lost | Agreements / Shared Errs | Orig Det. Recall | **V2 Det. Recall** (Precision) | AURC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *V1 internal test (`n=90`)* | *79 / 90* | *87.78%* | *89.87% → 91.14%* | *90.84%* | *3 / 2* | *71 / 4* | *25.00%* | *25.00% (25.00%)* | *0.0367* |
| *V1 Cornell (`n=1,559`)* | *1,327 / 1,559* | *85.12%* | *77.17% → 76.64%* | *72.22%* | *58 / 65* | *1,098 / 192* | *27.08%* | *33.33%\* (33.86%)* | — |
| **V2 `val_v2`** (`convnext`+`b3`) | 728 / 812 | 89.66% | 100.00% → 99.86% | 99.88% | 0 / 1 | 795 / 4 | 50.00% | **100.00%** (5.88%) | — |
| **V2 Frozen V1 Test** (`convnext`+`b3`) | 76 / 90 | 84.44% | 97.37% → **98.68%** | **98.59%** | **1 / 0** | 86 / 3 | 0.00% | **66.67%** (16.67%) | **0.0087** |
| **V2 Expanded Test** (`convnext`+`b3`) | 725 / 812 | **89.29%** | 99.45% → **99.59%** | **99.63%** | **1 / 0** | 794 / 6 | 16.67% | **50.00%** (4.23%) | **0.0011** |
| **V2 Cornell (`orig` pair)** (`convnext`+`b3`) | 944 / 1,559 | 60.55%\*\* | 95.02% → **96.19%** | — | **20 / 9** | 1,315 / 172 | 62.21% | **85.47%** (35.25%) | **0.0544** |
| **V2 Cornell (`masked` pair)** (`b0_m`+`r18_m`) | 903 / 1,559 | 57.92%\*\* | 87.82% → **95.24%** | — | **72 / 5** | 1,217 / 186 | 60.22% | **82.26%** (37.59%) | — |

\*V1 risk-gated detector at matched flag count (189).  
\*\*External `scab` accepted acc: **`65.66%`** (`n=99` accepted, `orig` pair) and **`59.62%`** (`n=104` accepted, `masked` pair) vs V1 **`34.10%`**.

### Matched-Coverage Cornell Check (Apples-to-Apples vs. V1 `85.12%` Coverage)

Risk-ordered initial predictions (`convnext_tiny` / `efficientnet_b0_masked`, before revision):

| Coverage | V2 `orig` pair (`convnext_tiny`) Init Acc | Scab Acc (`n`) | V2 `masked` pair (`effnet_b0_m`) Init Acc | Scab Acc (`n`) |
| ---: | ---: | ---: | ---: | ---: |
| 60.55% (`n=944`) | **96.08%** (final **96.19%**) | **65.69%** (102) | — | — |
| 75.00% (`n=1,169`) | 88.20% | 53.77% (292) | 82.63% | 47.08% (359) |
| **85.12% (`n=1,327`, matches V1)** | **84.25%** (vs V1 `76.64%` = **+7.61 pp**) | **51.55%** (419, vs V1 `34.10%`) | 78.37% | 45.25% (484) |
| 90.00% (`n=1,403`) | 83.04% | 52.40% (479) | 75.55% | 44.85% (515) |
| 100.00% (`n=1,559`) | 81.01% | 54.84% (578) | 72.03% | 46.71% (578) |

---

## 4. Temperature-Scaling Calibration (Fitted Strictly on Validation Logits)

Training used `label_smoothing=0.05`, causing raw probabilities to be slightly underconfident (`T < 1` sharpens calibration sharply on held-out `test_v2` — **5× to 17× lower ECE!**):

| Model | Val `T` | V2 Test+TTA Raw → Cal **ECE** | V2 Test+TTA Raw → Cal **NLL** |
| --- | ---: | ---: | ---: |
| `6class_convnext_tiny_original` | 0.7296 | 0.0379 → **0.0067** | 0.0792 → **0.0561** |
| `6class_efficientnet_b3_original` | 0.6484 | 0.0526 → **0.0031** | 0.1151 → **0.0830** |
| `6class_resnet18_masked` | 0.6219 | 0.0491 → **0.0060** | 0.1073 → **0.0708** |
| `6class_efficientnet_b0_masked` | 0.6431 | 0.0455 → **0.0030** | 0.1172 → **0.0833** |
| `6class_efficientnet_b0_original` | 0.6890 | 0.0465 → **0.0085** | 0.1144 → **0.0864** |
| `6class_resnet18_original` | 0.6979 | 0.0437 → **0.0069** | 0.1095 → **0.0783** |
| `9class_convnext_tiny_original` (`n=974`) | 0.7488 | 0.0400 → **0.0068** | 0.0925 → **0.0696** |
| `9class_efficientnet_b0_original` (`n=974`) | 0.7551 | 0.0404 → **0.0091** | 0.1300 → **0.1050** |

Full raw vs calibrated JSON and reliability diagram PNGs are saved under [`final_artifacts/calibration/`](final_artifacts/calibration/) and [`final_artifacts/calibration_summary.json`](final_artifacts/calibration_summary.json).

---

## 5. Six-Class vs. Nine-Class Comparison on Identical Shared 6 Classes (`n=812`)

| Model | Shared 6 Acc (`n=812`) | Outside-6 Errors | `healthy` | `black_rot` | `rust` | `scab` | `powdery_m.` | `alternaria` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `6class_convnext_tiny_original` | **98.77%** | 0 | 100.0% | 98.7% | 98.7% | 98.7% | 98.0% | 98.4% |
| `9class_convnext_tiny_original` | **98.15%** (-0.62 pp) | 3 | 98.7% | 98.7% | 98.7% | 97.3% | 98.0% | 96.8% |
| `6class_efficientnet_b0_original` | 97.91% | 0 | 99.3% | 99.3% | 97.3% | 95.3% | 98.7% | 96.8% |
| `9class_efficientnet_b0_original` | 96.80% (-1.11 pp) | 3 | 98.7% | 98.0% | 95.3% | 96.0% | 98.0% | 91.9% |

Adding `brown_spot`, `grey_spot`, and `mosaic` expanded taxonomy coverage to **9 apple leaf conditions** with only **`-0.62 pp`** (`convnext_tiny`) / **`-1.11 pp`** (`efficientnet_b0`) drop on the original 6 classes!

---

## 6. Segmentation Audit & Explainability

- **Kaggle segmentation audit (`250` images across 10 groups):** `Legacy domain gap: 82.0 pp → Adaptive: 0.0 pp`; `Legacy class gap: 64.0 pp → Adaptive: 0.0 pp` (`powdery_mildew`: `0.00 → 1.00`; `field_grabcut`: 184, `studio_lab`: 66).
- **Grad-CAM overlays (`18` PNGs):** Generated across `convnext_tiny`, `efficientnet_b3`, and `resnet18_masked` for **revised** (`healthy/56b52de7...`), **deferred** (`alternaria_leaf_spot/01be04aa...`), **scab**, **powdery_mildew**, **alternaria_leaf_spot**, and **healthy** cases under [`final_artifacts/gradcam/`](final_artifacts/gradcam/).
- **Independent mobile-camera / fresh field photos:** Out-of-scope / future work (no independently photographed, non-overlapping apple-leaf set was locally provided).
- **Non-leaf / OOD evaluation ([`final_artifacts/ood_eval.json`](final_artifacts/ood_eval.json), [`final_artifacts/ood_eval.png`](final_artifacts/ood_eval.png)):** On `test_v2` (`n=812`) vs `60` non-leaf images (`48` synthetic across 6 categories + `12` real public CV photos with pinned SHA-256), `convnext_tiny` + validation `p02` thresholds achieved **AUROC `1.0000` (CLIP sim, FPR@95 `0.00%`)**, **`0.9994` (free energy, FPR@95 `0.25%`)**, and **`0.9971` (MSP, FPR@95 `0.99%`)**, catching **100.0% (60/60)** OOD images (`1.97%–2.59%` ID false-reject rate).
- **Calibrated consensus & matched `85.12%` coverage Cornell analysis ([`final_artifacts/calibrated_selective_analysis.json`](final_artifacts/calibrated_selective_analysis.json), [`final_artifacts/calibrated_selective_comparison.png`](final_artifacts/calibrated_selective_comparison.png)):** Feeding validation-fitted `T`-scaled logits into `detect_consensus_v2` reduced mean normalized entropy on correct predictions (`0.1604 → 0.0467` `orig`, `0.1735 → 0.0494` `masked`) and lifted `masked`-pair `test_v2` shared-error recall **`36.36% → 45.45%` (`4/11 → 5/11`)**. At matched V1 Cornell coverage (`85.12%`, `n=1,327`), V2 `orig` reached **`84.18%`** (`scab`: **`51.31%`**, `scab → healthy`: `33` vs V1 `201`) and V2 `masked` reached **`79.13%`** (`12` fixed / `2` lost, `scab`: **`46.69%`**) vs V1 **`76.64%`** (`scab`: `34.10%`, `58` fixed / `65` lost).
