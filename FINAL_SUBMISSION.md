# Leafy V2 — Final Semester Project Submission

**Field evaluation update through V2.8.** The submission and public demo use the released V2 models. See the [matched field comparison](FIELD_RESULTS.md) for subsequent experiments, coverage limits and the distinction between validation scores and upload performance.

**Repository:** [krishnaagarwal2025-a11y/Leafy](https://github.com/krishnaagarwal2025-a11y/Leafy) (`main` branch)  
**Live Public Demo (Leafy V2):** [https://leafy-apple-diagnosis.streamlit.app/](https://leafy-apple-diagnosis.streamlit.app/)  
**Production Model Release:** [`v2.0-kaggle-t4`](https://github.com/krishnaagarwal2025-a11y/Leafy/releases/tag/v2.0-kaggle-t4) (`203.75 MB`, SHA-256 verified)  
**Primary Analysis Artifacts:** [`RESULTS_T4.md`](experiments/v2/expanded/RESULTS_T4.md) · [`results/REPORT.md`](results/REPORT.md) · [`final_artifacts/`](experiments/v2/expanded/final_artifacts/) · [`release_manifest.json`](experiments/v2/expanded/release_manifest.json)

---

## 1. Problem Statement & Research Question

Apple foliar diseases such as scab, cedar apple rust, black rot (frogeye leaf spot), powdery mildew, and Alternaria leaf spot cause significant orchard yield loss. Standard deep classifiers can achieve high in-distribution accuracy yet still make confident **shared errors** under field domain shift (e.g., classifying diseased `scab` leaves as `healthy` or `rust`).

**Research Question:** Can a dual-backbone vision system paired with training-only retrieval evidence (`CLIP ViT-B/32` + `FAISS`), validation-only class trust, and selective re-evaluation:
1. Accurately classify **six** (and optionally **nine**) apple leaf conditions?
2. Eliminate domain/class shortcuts caused by naive background segmentation?
3. Reliably catch **shared errors** (cases where both models agree on a wrong label) and selectively **retain, revise, or defer** predictions—improving external generalization on untouched Cornell Plant Pathology 2020 field images?

---

## 2. Dataset Expansion & Zero-Leakage Deduplication Audit

Pinned sources with exact Git blob SHA-1 verification:
- [AppleLeaf9](https://github.com/JasonYangCode/AppleLeaf9/tree/0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2) (CC BY 4.0, commit `0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2`)
- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color) (commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`, supplementary apple folders)
- External untouched holdout: [Cornell Plant Pathology 2020](https://huggingface.co/datasets/InriaXagriscienceFM/apple_plant_pathology_2020_fgvc7_classification/tree/7635bc2638ff7b7ab056c8111744810f7d38f6d0) (`1,559` eligible: `405` `healthy`, `576` `rust`, `578` `scab`)

Every candidate image was screened via exact decoded pixel SHA-256 and 64-bit dHash (Hamming distance ≤ 4 across original, mirror, flip, and mirror+flip) against all 598 frozen V1 split rows, all 1,821 Cornell images, and previously retained images (`0` cross-class conflicts retained):

| Exclusion Reason | 6-Class Pool | Extra 3 Classes | Total Removed |
| --- | ---: | ---: | ---: |
| `cornell_overlap` | 1,363 (`rust`: 751, `healthy`: 412, `scab`: 200) | 0 | **1,363** |
| `duplicate` | 171 | 36 | **207** |
| `v1_overlap` | 41 | 3 | **44** |

| Manifest | SHA-256 (prefix) | Total | Train | Val V2 | Test V2 | Frozen V1 Test |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [`manifest_6class.csv`](experiments/v2/expanded/manifest_6class.csv) | `0fac05c48281…` | **7,035** | 5,411 | 812 | 812 | 90 (preserved) |
| [`manifest_9class.csv`](experiments/v2/expanded/manifest_9class.csv) | `8d12b27ebb5c…` | **8,117** | 6,169 | 974 | 974 | 90 (preserved) |

PlantVillage studio photos were intentionally blended into `black_rot` (23.3%), `scab` (22.1%), and `rust` (8.5%) alongside `healthy` so studio background cannot act as an exclusive `healthy` shortcut. `alternaria_leaf_spot` remains the smallest 6-class label (`287` train / `62` val / `62` test).

![Dataset Expansion Progression](experiments/v2/expanded/charts/dataset_expansion.png)

---

## 3. Segmentation Shortcut Root-Cause & Adaptive Fix

The legacy HSV-green contour mask (`isolate_legacy`) created a severe domain and class shortcut: it replaced backgrounds on **94.17%** of audited PlantVillage studio images vs **14.17%** of AppleLeaf9 field images (**80.00 pp** domain gap) and **0.00%** of `powdery_mildew` (**96.67 pp** class gap; on the Kaggle 250-image audit: **82.0 pp** domain / **64.0 pp** class gap).

**Fix (`leafy/v2/segment.py`):**
- Uniform studio backgrounds (detected via robust CIELAB border spread) use CIELAB foreground segmentation preserving white powdery coating and brown lesions.
- Natural field photos use a symptom-aware GrabCut trimap (vegetation Excess Green + warm rust/necrosis + leaf-connected powdery pixels) with hole filling and conservative elliptical dilation (`0.045`).
- **Result:** **100.00%** mask coverage across every class and source (**`0.00 pp` domain gap, `0.00 pp` class gap**), with `86.78%` white retention on `powdery_mildew` and `73.74%` warm-lesion retention on `scab`.

![Segmentation Bias Fix Audit](experiments/v2/expanded/charts/segmentation_bias_fix.png)

---

## 4. All 8 Completed Kaggle Tesla T4 Models & 6-vs-9-Class Comparison

Hardware: Kaggle free-tier **Tesla T4** (`15.64 GB VRAM`, `CUDA 13.0`, `PyTorch 2.11.0+cu130`, `scriptVersionId=387420944`, runtime **`5316.8s`**, commit `c14f28f`, zero errors).

| Model | Mode / Size | Best Ep / Time | Val Macro-F1 | Frozen V1 Test (n=90, 1v / +TTA) | Expanded V2 Test (1v / +TTA) | V2 Latency (1v / 4v TTA) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| *V1 `resnet18`* | *frozen + LogReg (418)* | — | *80.89%* | *83.33% / —* | — | — |
| *V1 `efficientnet_b0`* | *frozen + LogReg (418)* | — | *93.34%* | *82.22% / —* | — | — |
| `6class_resnet18_original` | `original` / 224px | ep 11 / 155.5s | 96.83% | 90.00% / 91.11% | 97.17% / 97.54% | 0.65 / 1.91 ms |
| **`6class_resnet18_masked`** | **`masked` / 224px** | ep 13 / 699.5s | 97.15% | **95.56% / 96.67%** | 97.78% / **98.15%** | 0.61 / 1.82 ms |
| `6class_efficientnet_b0_original` | `original` / 224px | ep 15 / 184.7s | 97.54% | 92.22% / 91.11% | 96.92% / 97.91% | 0.91 / 2.88 ms |
| `6class_efficientnet_b0_masked` | `masked` / 224px | ep 11 / 152.1s\* | 97.51% | 90.00% / 92.22% | 96.06% / 97.17% | 0.82 / 2.71 ms |
| **`6class_efficientnet_b3_original`** | **`original` / 300px** | ep 4 / 651.7s | 97.92% | 93.33% / 94.44% | 97.41% / **98.52%** | 3.05 / 11.31 ms |
| **`6class_convnext_tiny_original`** | **`original` / 224px** | ep 10 / 567.9s | **99.11%** | **95.56% / 96.67%** | **98.65% / 98.77%** | 1.73 / 6.16 ms |
| **`9class_convnext_tiny_original`** | **`original` / 224px** | ep 6 / 693.4s | **98.58%** | 92.22% / 93.33%\*\* | **98.25% / 98.25%** (`n=974`) | 1.72 / 6.19 ms |
| `9class_efficientnet_b0_original` | `original` / 224px | ep 12 / 211.9s | 95.96% | 90.00% / 88.89%\*\* | 96.71% / 97.23% (`n=974`) | 0.88 / 2.87 ms |

\*Reused disk-cached adaptive masks. \*\*9-class head evaluated on 6-class frozen V1 test.

**6-class vs 9-class on identical shared 6 classes (`test_v2`, `n=812`):** Adding `brown_spot`, `grey_spot`, and `mosaic` yielded **`98.15%`** vs **`98.77%`** (`-0.62 pp`, only `3` outside-6 errors) for `convnext_tiny` and **`96.80%`** vs **`97.91%`** (`-1.11 pp`, `3` outside-6 errors) for `efficientnet_b0`.

![V1 vs V2 Frozen Test Accuracy](experiments/v2/expanded/charts/v1_vs_v2_frozen_test.png)

![V2 6-Class Training Curves](experiments/v2/expanded/final_artifacts/training_curves_6class.png)

---

## 5. Controlled Masking Ablations & Untouched Cornell 2020 (`n=1,559`)

| Model | Cornell Acc (100% cov) | Macro-F1 (3) | **Scab Recall (n=578)** | Rust Recall | Healthy Recall | **False Healthy** | Outside 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *V1 `resnet18`* | *65.11%* | *66.12%* | *38.06%* | *80.56%* | *81.73%* | *275* | *115* |
| *V1 `efficientnet_b0`* | *72.42%* | *73.63%* | *45.67%* | *87.85%* | *88.64%* | *231* | *104* |
| `6class_efficientnet_b0_original` | 66.71% | 65.02% | 25.61% | 98.61% | 80.00% | 70 | 43 |
| **`6class_efficientnet_b0_masked`** | **72.03%** (+5.32 pp) | **72.95%** | **46.71% (+21.10 pp)** | 97.22% | 72.35% | **46** | 72 |
| `6class_resnet18_original` | 77.04% | 76.96% | 44.98% | **99.31%** | 91.11% | 57 | **23** |
| **`6class_resnet18_masked`** | **79.73%** (+2.69 pp) | **80.83%** | **59.69% (+14.71 pp)** | 98.61% | 81.48% | **38** | 51 |
| `6class_efficientnet_b3_original` | 79.22% | 79.72% | 52.94% | 99.13% | 88.40% | 48 | 30 |
| **`6class_convnext_tiny_original`** | **81.01%** | **81.75%** | 54.84% | 99.13% | **92.59%** | **34** | **23** |

Adaptive masking cut shortcut bias and boosted external `scab` recall by **`+14.71 pp`** (`resnet18`) and **`+21.10 pp`** (`efficientnet_b0`). False-healthy errors on `scab` dropped from **`204`** (V1 `effnet_b0`) to **`34`** (`convnext_tiny`), shifting the dominant residual error to **`scab → rust`** (`220` for `convnext_tiny`, `175` for `resnet18_masked`).

![Controlled Masking Ablation](experiments/v2/expanded/charts/masking_ablation_scab.png)

![Cornell 2020 External Comparison](experiments/v2/expanded/charts/cornell_external_comparison.png)

---

## 6. Selective Re-Evaluation, Calibrated Consensus & Matched-Coverage Cornell

CLIP ViT-B/32 + FAISS training-only index (`5,411` train embeddings), validation-only Laplace class trust, and `detect_consensus_v2` (retrieval support, normalized entropy, Jensen-Shannon divergence, class trust, competing majority conflict).

### Validation-Calibrated Operating Points (`th = 0.29`, raw logits for internal / val-`T` for Cornell)

| Split / Pair | Accepted / Total | Coverage | Initial → Final Acc | Fixed / Lost | Shared Errs | Orig Det. Recall | **V2 Det. Recall** (Prec.) | AURC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *V1 internal test (`n=90`)* | *79 / 90* | *87.78%* | *89.87% → 91.14%* | *3 / 2* | *4* | *25.00%* | *25.00% (25.00%)* | *0.0367* |
| *V1 Cornell (`n=1,559`)* | *1,327 / 1,559* | *85.12%* | *77.17% → 76.64%* | *58 / 65* | *192* | *27.08%* | *33.33% (33.86%)\** | — |
| V2 `val_v2` (`convnext`+`b3`) | 728 / 812 | 89.66% | 100.00% → 99.86% | 0 / 1 | 4 | 50.00% | **100.00%** (5.88%) | 0.0005 |
| **V2 Frozen V1 Test** (`convnext`+`b3`) | 76 / 90 | 84.44% | 97.37% → **98.68%** | **1 / 0** | 3 | 0.00% | **66.67%** (16.67%) | **0.0087** |
| **V2 Expanded Test** (`convnext`+`b3`) | 725 / 812 | **89.29%** | 99.45% → **99.59%** | **1 / 0** | 6 | 16.67% | **50.00%** (4.23%) | **0.0011** |
| **V2 Cornell `orig`** (`convnext`+`b3`) | 944 / 1,559 | 60.55% | 95.02% → **96.19%** | **20 / 9** | 172 | 62.21% | **85.47%** (35.25%) | **0.0544** |
| **V2 Cornell `masked`** (`b0_m`+`r18_m`) | 903 / 1,559 | 57.92% | 87.82% → **95.24%** | **72 / 5** | 186 | 60.22% | **82.26%** (37.59%) | — |

\*V1 risk-gated detector at matched flag count (189).

### Exact Matched V1 Coverage (`85.12%`, `n=1,327`) on Cornell 2020 (No Test/Cornell Tuning)

Ranked strictly by ascending `risk_score` ([`calibrated_selective_analysis.json`](experiments/v2/expanded/final_artifacts/calibrated_selective_analysis.json)):

| System (`n=1,327`, `85.12%` cov) | Init → Final Acc | Shared-3 Macro-F1 | Fixed / Lost (in top 1,327) | **Accepted `scab` Acc (`n`)** | `scab → rust` | `scab → healthy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *V1 CNN pair (verified `decisions.csv`)* | *77.17% → 76.64%* | — | *58 / 65* | *34.10% (133/390)* | *56* | *201* |
| **V2 `masked` pair** (`effnet_b0_m`+`r18_m`) | 78.37% → **79.13%** (+2.49 pp) | **79.45%** | **12 / 2** | **46.69% (226/484, +12.59 pp)** | 194 | **45** |
| **V2 `orig` pair** (`convnext`+`b3`) | 84.25% → **84.18%** (+7.54 pp) | **83.10%** | 2 / 3 | **51.31% (215/419, +17.21 pp)** | 166 | **33 (-83.6%)** |

### Raw vs. Validation-Fitted `T`-Scaled Logits Inside `detect_consensus_v2` (`test_v2`, `n=812`)

- Mean normalized entropy on correct predictions dropped **`0.1604 → 0.0467`** (`orig` pair) and **`0.1735 → 0.0494`** (`masked` pair).
- **`orig` pair:** `th=0.29 → 0.25`; accepted acc **`99.59%` → `99.59%`** (`cov`: `89.29% → 89.16%`, **`2` fixed / `0` lost** vs `1` / `0`), shared-error recall `50.0%`, AURC `0.00105 → 0.00116`.
- **`masked` pair:** `th=0.42 → 0.36`; accepted acc **`98.94% → 99.06%`** (`cov`: `92.73% → 92.00%`, `3` fixed / `0` lost), **shared-error recall `36.36% → 45.45%` (`4/11 → 5/11`)**, precision `8.51% → 10.00%`.

![V2 Risk-Coverage Curves](experiments/v2/expanded/final_artifacts/risk_coverage_v2.png)

![Calibrated Consensus and Matched Coverage](experiments/v2/expanded/final_artifacts/calibrated_selective_comparison.png)

---

## 7. Calibration (Temperature Scaling) & Non-Leaf / OOD Rejection

### Temperature Scaling (Fitted Strictly on Validation Logits)

Because training used `label_smoothing=0.05`, raw probabilities are slightly underconfident (`T < 1`). Validation-fitted temperature scaling reduced `test_v2_tta` ECE **5×–17×** across all 8 models ([`calibration_summary.json`](experiments/v2/expanded/final_artifacts/calibration_summary.json), [`calibration/`](experiments/v2/expanded/final_artifacts/calibration/)):

- `6class_convnext_tiny_original` (`T=0.7296`): ECE `0.0379 →` **`0.0067`**, NLL `0.0792 →` **`0.0561`**
- `6class_efficientnet_b3_original` (`T=0.6484`): ECE `0.0526 →` **`0.0031`**, NLL `0.1151 →` **`0.0830`**
- `6class_resnet18_masked` (`T=0.6219`): ECE `0.0491 →` **`0.0060`**, NLL `0.1073 →` **`0.0708`**
- `9class_convnext_tiny_original` (`T=0.7488`, `n=974`): ECE `0.0400 →` **`0.0068`**, NLL `0.0925 →` **`0.0696`**

*(Caveat: on domain-shifted Cornell 2020, sharpening `T < 1` raises ECE slightly — e.g., `convnext_tiny` `0.0804 → 0.1311` — an expected consequence of fitting `T` on in-distribution validation rather than shifted data.)*

### Non-Leaf / OOD Rejection Evaluation (Strictly Zero Tuning on Test or OOD)

Evaluated in-distribution `test_v2` (`n=812`) against **`60` reproducible non-leaf images** (`48` synthetic across 6 categories: solid, gradient, geometric, noise, texture, charts + `12` real public CV benchmark photos with pinned SHA-256 checksums in [`ood_eval.json`](experiments/v2/expanded/final_artifacts/ood_eval.json)):

| Detector (`6class_convnext_tiny_original`) | AUROC (All 60) | FPR@95%TPR | AUROC (12 Public Photos) | Val `p02` OOD Detect Rate | ID False-Reject Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| **CLIP top-1 cosine sim** (`th = 0.9233`) | **1.00000** | **0.00%** | **1.00000** | **100.0% (60/60)** | 2.59% |
| **Free energy `-logsumexp(z)`** (`th = -3.57`) | **0.99936** | **0.25%** | **0.99959** | **100.0% (60/60)** | **1.97%** |
| **MSP raw** (`th = 0.9052`) | **0.99709** | **0.99%** | **0.99877** | **100.0% (60/60)** | 2.34% |
| *Hardcoded fallback `clip < 0.62` (ref)* | — | — | — | *20.0% (75% photos / 6.25% synth)* | *0.00%* |

![OOD Detection ROC and Histograms](experiments/v2/expanded/final_artifacts/ood_eval.png)

---

## 8. Explainability (Grad-CAM) & Live Deployment Architecture

- **18 Grad-CAM overlays** saved under [`experiments/v2/expanded/final_artifacts/gradcam/`](experiments/v2/expanded/final_artifacts/gradcam/) across `convnext_tiny`, `efficientnet_b3`, and `resnet18_masked` for revised, deferred, `scab`, `powdery_mildew`, `alternaria_leaf_spot`, and `healthy` cases.
- **Public Streamlit deployment ([`hosted/streamlit_app.py`](hosted/streamlit_app.py) → [`app.py`](app.py)):**
  - Serves **Leafy V2** (`convnext_tiny` + `efficientnet_b3`, validation-fitted temperature scaling, 4-view TTA, CLIP ViT-B/32 retrieval over `5,411` deduplicated training embeddings, upgraded `detect_consensus_v2`, non-blocking quality checks, OOD warning from `ood_calibration.json`, Grad-CAM overlays for both models).
  - Weights and metadata are fetched on demand from GitHub Release [`v2.0-kaggle-t4`](https://github.com/krishnaagarwal2025-a11y/Leafy/releases/tag/v2.0-kaggle-t4) with strict SHA-256 verification ([`leafy/v2/release.py`](leafy/v2/release.py))—zero `.pt`/`.npy` binaries committed to Git.
  - Zero API keys and zero external VLM calls on `hosted/streamlit_app.py`.
  - Clean optional `cv2` guards: Streamlit Cloud Python 3.12 CPU wheels run seamlessly without OpenCV; local `.venv` installations additionally unlock adaptive CIELAB/GrabCut mask previews and lazy-loaded `resnet18_masked` (`59.69%` Cornell `scab` recall).

| Sample Revised Case (`convnext_tiny`) | `efficientnet_b3` | `resnet18_masked` |
| :---: | :---: | :---: |
| ![Revised ConvNeXt](experiments/v2/expanded/final_artifacts/gradcam/revised_convnext_tiny.png) | ![Revised EffNetB3](experiments/v2/expanded/final_artifacts/gradcam/revised_efficientnet_b3.png) | ![Revised ResNet18 Masked](experiments/v2/expanded/final_artifacts/gradcam/revised_resnet18.png) |

---

## 9. V1 Cloud VLM Workflow Status (Preserved Untouched)

Automated GitHub Actions workflow status on `main` (untouched checkpoint files: `results/answers.json`, `results/progress.csv`, `results/retry.json`):
- **`qwen/qwen3.8-27b` (Groq, zero-shot):** **180/180 COMPLETE** — val acc `56.67%` (ECE `0.2175`), test acc `41.11%` (macro-F1 `37.33%`, ECE `0.3630`), strong `powdery_mildew` (`0.786` F1), `0.000` recall on `alternaria_leaf_spot`.
- **`gemini-helium` (Google, zero-shot):** **72/180 partial** (`108` remaining; earliest retry `2026-12-24T17:32:17+00:00`). Paired VLM selective re-evaluation starts automatically once both first passes finish.

---

## 10. Honest Limitations & Out-of-Scope Work

1. **Independent mobile-camera / fresh field collection:** Explicitly **out-of-scope / future work** because no independently photographed, non-overlapping apple-leaf holdout set was locally available for screening via SHA-256 + dHash against V2 + Cornell.
2. **Shared-source provenance:** AppleLeaf9 incorporates Plant Pathology Challenge material; pixel + 4-variant dHash screening removed **1,363 Cornell overlaps**, yet strict orchard/tree/leaf independence cannot be guaranteed.
3. **Domain shift & `scab → rust` confusion:** At the tight validation risk cutoff (`0.29`), Cornell defers `~39–42%` of shifted field photos; full-coverage Cornell `scab` recall is `54.84%` (`convnext_tiny`) / `59.69%` (`resnet18_masked`), with `scab → rust` remaining the primary confusion (`220` / `175` images).
4. **Small frozen V1 test & low `alternaria_leaf_spot` count:** `n=90` (1 image = `1.11 pp`); only `411` clean `alternaria_leaf_spot` images exist across both pinned repositories.
5. **Calibration under domain shift:** Validation-fitted `T < 1` sharpens in-distribution probabilities (ECE ↓ 5×–17×) but can slightly over-sharpen shifted Cornell images.

---

## 11. Exact Reproduction Commands

```powershell
# Setup & tests (with cv2 in .venv and without cv2 in system Python)
.venv\Scripts\python.exe -m unittest discover -s tests -v
python -m unittest discover -s tests -v

# Regenerate Phase 3-5 artifacts + OOD + calibrated selective + matched-coverage analyses
.venv\Scripts\python.exe -m leafy.v2.report_artifacts
.venv\Scripts\python.exe -m leafy.v2.final_analyses

# Run Leafy V2 Streamlit app locally (fetches verified release v2.0-kaggle-t4 if missing)
.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.fileWatcherType=none

# Offline V1 case-study demo (no API keys required)
.venv\Scripts\python.exe -m leafy.demo
```

---

## 12. Citations

1. Yang, Q., Duan, S., & Wang, L. (2022). *Efficient Identification of Apple Leaf Diseases in the Wild Using Convolutional Neural Networks.* Agronomy 12(11), 2784. [DOI](https://doi.org/10.3390/agronomy12112784). (AppleLeaf9, CC BY 4.0)
2. Thapa, R. et al. (2020). *The Plant Pathology Challenge 2020 data set to classify foliar disease of apples.* Applications in Plant Sciences. [PMC7526434](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526434/).
3. Hughes, D. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset).
4. Penn State Extension. *Pome Fruit Disease: Black Rot and Frogeye Leaf Spot.* [Link](https://extension.psu.edu/pome-fruit-disease-black-rot-and-frogeye-leaf-spot).
5. Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32).
6. Base paper reference: [IEEE Access 2026](https://doi.org/10.1109/ACCESS.2026.3662282).
