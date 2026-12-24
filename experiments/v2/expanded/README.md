# Leafy V2 — Expanded AppleLeaf9 Dataset & Fixed Segmentation

**Branch:** `main` (Leafy V2 merged, Kaggle T4 training complete, live app switched).  
**GPU training status:** **COMPLETE** on free-tier Kaggle Tesla T4 (`5316.8s`, 8/8 models, zero errors) — see [`RESULTS_T4.md`](RESULTS_T4.md) and [`../../../FINAL_SUBMISSION.md`](../../../FINAL_SUBMISSION.md).

## 1. Label Mapping & Expansion

Pinned sources:
- [AppleLeaf9](https://github.com/JasonYangCode/AppleLeaf9/tree/0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2) (commit `0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2`, 14,582 leaf images across 9 classes)
- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color) (commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`, supplementary apple folders only)

| Leafy label | Source folder | Notes |
| --- | --- | --- |
| `healthy` | AppleLeaf9 `Health` + PV `Apple___healthy` | Core 6-class |
| `black_rot` | AppleLeaf9 `Frogeye leaf spot` + PV `Apple___Black_rot` | Verified leaf-spot symptom of *Botryosphaeria obtusa* |
| `rust` | AppleLeaf9 `Rust` + PV `Apple___Cedar_apple_rust` | Core 6-class |
| `scab` | AppleLeaf9 `Scab` + PV `Apple___Apple_scab` | Core 6-class |
| `powdery_mildew` | AppleLeaf9 `Powdery mildew` | Priority expansion (1,184 total in AL9) |
| `alternaria_leaf_spot` | AppleLeaf9 `Alternaria leaf spot` | Priority expansion (417 total in AL9) |
| `brown_spot` | AppleLeaf9 `Brown spot` | New 9-class taxonomy research class |
| `grey_spot` | AppleLeaf9 `Grey spot` | New 9-class taxonomy research class |
| `mosaic` | AppleLeaf9 `Mosaic` | New 9-class taxonomy research class |

See [`label_mapping.json`](label_mapping.json).

## 2. Deduplication & Leakage Screening

Every candidate image was screened with exact decoded pixel SHA-256 and 64-bit difference hash (Hamming distance ≤ 4 across original, horizontal mirror, vertical flip, and mirror+flip) against:
1. All 598 frozen V1 split rows (418 train / 90 validation / 90 test).
2. All 1,821 Cornell Plant Pathology 2020 images (`experiments/v2/cornell-dhash.json`, pixel-only fingerprints).
3. All previously retained additions (same-class duplicates removed; cross-class conflicts drop both).

Exact exclusions recorded in [`audit_summary.json`](audit_summary.json), [`excluded_6class.json`](excluded_6class.json), and [`excluded_extra3.json`](excluded_extra3.json):
- **6-class pool (9,487 candidates + V1 base):** excluded **1,363 `cornell_overlap`** (`rust`: 751, `healthy`: 412, `scab`: 200), **171 `duplicate`**, **41 `v1_overlap`**, **0 conflicts**.
- **Extra 3 classes (1,121 candidates):** excluded **36 `duplicate`**, **3 `v1_overlap`**, **0 `cornell_overlap`**, **0 conflicts**.

## 3. Final Manifests & Domain Balance

Both manifests enforce zero pixel overlap between `train` and every holdout split (`validation`, `test`, `val_v2`, `test_v2`).

- **`manifest_6class.csv`** (`SHA-256: 0fac05c482815bf598dfb900a54709c26739740af654185dd62c2c1b1639bb3f`): **7,035 unique images** (`train`: **5,411**, frozen V1 `validation`: **90**, frozen V1 `test`: **90**, expanded stratified `val_v2`: **812**, `test_v2`: **812**).
- **`manifest_9class.csv`** (`SHA-256: 8d12b27ebb5ce70bbe4e2ff40864066d857c0fa21305301edc4b8f2e62d00448`): **8,117 unique images** (`train`: **6,169**, frozen V1 `validation`: **90**, frozen V1 `test`: **90**, expanded stratified `val_v2`: **974**, `test_v2`: **974**).

| Class | Total (9-class) | Train | Val V2 (incl. 15 V1) | Test V2 (incl. 15 V1) | Train source mix (AL9 / PV) |
| --- | ---: | ---: | ---: | ---: | --- |
| `healthy` | 1,430 | 1,130 | 150 | 150 | 70 / 1,060 |
| `black_rot` | 1,430 | 1,130 | 150 | 150 | 867 / 263 |
| `rust` | 1,150 | 850 | 150 | 150 | 778 / 72 |
| `scab` | 1,430 | 1,130 | 150 | 150 | 880 / 250 |
| `powdery_mildew` | 1,184 | 884 | 150 | 150 | 884 / 0 |
| `alternaria_leaf_spot` | 411 | 287 | 62 | 62 | 287 / 0 |
| `brown_spot` | 381 | 267 | 57 | 57 | 267 / 0 |
| `grey_spot` | 334 | 234 | 50 | 50 | 234 / 0 |
| `mosaic` | 367 | 257 | 55 | 55 | 257 / 0 |

PlantVillage studio images were intentionally blended into `black_rot` (23.3%), `scab` (22.1%), and `rust` (8.5%) so a uniform studio background is not exclusive to `healthy` (reducing the false-healthy shortcut risk).

## 4. Segmentation Fix & Before/After Audit

Root cause diagnosed from Phase 2 `mask-audit.csv`: the legacy HSV-green mask replaced backgrounds on **91.3% of PlantVillage studio images** vs only **8.3% of AppleLeaf9 field images** and **0.0% of `powdery_mildew` images**.

The upgraded `leafy/v2/segment.py` uses CIELAB border-distance segmentation for uniform studio backgrounds and symptom-aware GrabCut (vegetation + warm necrosis + leaf-connected powdery white coating + hole fill + conservative dilation `0.045`) for field images.

Measured across **247 audited train/val photos** ([`segmentation_audit.json`](segmentation_audit.json), [`segmentation_comparison.png`](segmentation_comparison.png)):

| Metric | Legacy HSV-Green | Adaptive Disease-Aware |
| --- | ---: | ---: |
| Overall mask applied rate | 53.04% | **100.00%** |
| AppleLeaf9 applied rate | 14.17% | **100.00%** |
| PlantVillage applied rate | 94.17% | **100.00%** |
| **Domain gap (shortcut risk)** | **80.00 pp** | **0.00 pp** |
| **`powdery_mildew` applied rate** | **0.00%** | **100.00%** (86.78% white retention) |
| **`black_rot` AL9 applied rate** | **0.00%** | **100.00%** |
| **`scab` AL9 applied rate** | **0.00%** | **100.00%** (73.74% warm-lesion retention) |
| **Class gap (shortcut risk)** | **96.67 pp** | **0.00 pp** |

*Note: Mask applied rate measures coverage consistency and eliminates the class/domain shortcut; whether masked inputs beat unmasked inputs in classification accuracy must still be measured on GPU in controlled experiments.*

## 5. Run Free T4 GPU Training in Colab

Open **[Leafy_V2_GPU.ipynb](https://colab.research.google.com/github/krishnaagarwal2025-a11y/Leafy/blob/main/experiments/v2/expanded/Leafy_V2_GPU.ipynb)** in Google Colab, select **T4 GPU (free tier)**, and run all cells sequentially:
- **Stage A:** Core 4 baselines (`resnet18`, `efficientnet_b0` × `original`, `masked`)
- **Stage B:** Stronger backbones (`efficientnet_b3` @ 300px, `convnext_tiny` @ 224px)
- **Stage C:** 9-class taxonomy expansion (`convnext_tiny`, `efficientnet_b0`)
- **Stage D:** Training-only CLIP/FAISS retrieval index, upgraded consensus detector evaluation, training curves, and downloadable `leafy-v2-expanded-results.zip`
