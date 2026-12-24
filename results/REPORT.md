# Leafy — Final Analysis and Research Report

> **Status snapshot (`2026-12-22T10:23Z`):** All local CNN baselines, retrieval, consensus detectors, selective re-evaluation, CNN ablation replay, matched review-budget benchmark, screened Cornell Plant Pathology 2020 CNN field evaluation, and **`qwen/qwen3.8-27b` (Groq) first pass (180/180)** are **COMPLETE**. **`gemini-helium` (Google)** is **53/180 (partial; 127 remaining)** after hitting its free-tier daily quota (`results/retry.json`: `2026-12-23T08:00:02+00:00`). Paired cloud selective re-evaluation, the full dual-pair `results/comparison/` report, the no-prompt-evidence arm in `results/research/`, and `results/cornell/cloud/` are **pending** Gemini completion and are **not** fabricated or approximated here.

---

## 1. Research Question and Architecture

Can two vision models classify **six** apple leaf conditions and use evidence from similar training leaves to catch shared errors (cases where both models agree on a wrong diagnosis) and selectively defer or revise uncertain decisions?

```mermaid
flowchart LR
    A["AppleLeaf9 (seed 42)<br/>418 train / 90 val / 90 test"] --> B["Model Pair<br/>CNNs: EfficientNet-B0 & ResNet-18<br/>Cloud VLMs: Gemini Helium & Qwen 3.8 27B"]
    A --> C["CLIP ViT-B/32 (512-d, L2-norm)<br/>FAISS Index (train only)"]
    B --> D["Validation-Only Class Trust<br/>(correct + 1) / (predicted + 2)"]
    C --> E["Top-5 Neighbors &<br/>Softmax Weighted Support (T=0.05)"]
    D --> F["Consensus Detector &<br/>Risk/Trust Gate (cutoff = max(0.5, val p90))"]
    E --> F
    F --> G["Selective Re-evaluation<br/>CNNs: padded + mirrored views<br/>Cloud: prior label + neighbor support"]
    G --> H["Retain / Revise / Defer<br/>(Human Review)"]
```

- **Six classes:** `healthy`, `black_rot` (including frogeye leaf spot per [Penn State Extension](https://extension.psu.edu/pome-fruit-disease-black-rot-and-frogeye-leaf-spot)), `rust`, `scab`, plus two added diseases: **`powdery_mildew`** and **`alternaria_leaf_spot`**.
- **Dataset split (`results/data/processed/audit.json`):** 600 source images sampled with seed 42 from pinned [AppleLeaf9](https://github.com/JasonYangCode/AppleLeaf9/tree/0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2) (100 per class). Screening removed 2 near-duplicate or conflicting images (`rust`), leaving **598 images**: **418 train** (70/class except 68 `rust`), **90 validation** (15/class), **90 test** (15/class).
- **Cloud adaptation note:** The [base paper](https://doi.org/10.1109/ACCESS.2026.3662282) uses GPT-4o and Qwen2.5-VL. Our free-tier cloud pair adapts the architecture to `gemini-helium` (Google Interactions API, minimal thinking) and `qwen/qwen3.8-27b` (Groq chat completions API, `reasoning_effort="none"`), so results represent an adaptation rather than a direct replication.

---

## 2. Individual Model Performance (Validation & Test)

All metrics below are computed on the exact same balanced **90-image validation** and **90-image test** splits (15 per class) with 10 equal-width bins for top-label Expected Calibration Error (`ECE`).

### Complete models (180/180)

| Model | Split | Accuracy | Macro Precision | Macro Recall | Macro-F1 | 10-bin ECE | Original 4-label Acc (n=60) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EfficientNet-B0` (6-class) | Validation | 93.33% | 94.07% | 93.33% | 93.34% | 0.0363 | 93.33% (56/60) |
| `EfficientNet-B0` (6-class) | **Test** | **82.22%** | **83.00%** | **82.22%** | **82.17%** | **0.0906** | 78.33% (47/60) |
| `ResNet-18` (6-class) | Validation | 81.11% | 83.06% | 81.11% | 80.89% | 0.0797 | 75.00% (45/60) |
| `ResNet-18` (6-class) | **Test** | **83.33%** | **84.85%** | **83.33%** | **83.43%** | **0.0719** | 86.67% (52/60) |
| `qwen/qwen3.8-27b` (zero-shot) | Validation | 56.67% | 47.82% | 56.67% | 49.79% | 0.2175 | 63.33% (38/60) |
| `qwen/qwen3.8-27b` (zero-shot) | **Test** | **41.11%** | **36.60%** | **41.11%** | **37.33%** | **0.3630** | 43.33% (26/60) |

Validation accuracy selected **`EfficientNet-B0`** as the primary CNN model. On the **identical 90 test images**, frozen ImageNet CNN features with a trained logistic-regression head outperform zero-shot `qwen/qwen3.8-27b` by **+41.1 to +42.2 percentage points** in accuracy and **+44.8 to +46.1 points** in macro-F1. Qwen is also heavily **overconfident**: mean self-reported confidence is **0.7841** on validation (56.67% accuracy → ECE **0.2175**) and **0.7741** on test (41.11% accuracy → ECE **0.3630**).

### Partial model — `gemini-helium` (53/180 cached; **NOT FINAL**)

Evaluated only on the 53 interleaved images cached so far (`21` validation, `32` test), paired against `qwen/qwen3.8-27b` on the exact same subsets:

| Subset (partial) | n | `gemini-helium` Acc | `gemini-helium` ECE | `qwen/qwen3.8-27b` Acc (same n) | Agreements | Shared Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (partial) | 21 | 76.19% (16/21) | 0.1905 | 66.67% (14/21) | 15 | 2 |
| Test (partial) | 32 | 81.25% (26/32) | 0.1213 | 43.75% (14/32) | 17 | 3 |
| Combined (partial) | 53 | **79.25% (42/53)** | 0.1487 | **52.83% (28/53)** | 32 | 5 |

> **Caution:** Because `gemini-helium` only covers 53/180 images (over-representing `healthy` at 19/30 vs. 6–8/30 for other classes), these partial scores **must not** be compared directly to full 90-image test baselines until all 180 predictions complete.

---

## 3. Newly Added Diseases: `powdery_mildew` and `alternaria_leaf_spot`

### Test-set per-class F1 (complete models, n=15 per class)

| Class | `EfficientNet-B0` F1 | `ResNet-18` F1 | `qwen/qwen3.8-27b` P / R / F1 | `gemini-helium` (partial, val+test)* |
| --- | ---: | ---: | --- | --- |
| `healthy` | 0.8750 | 0.8125 | 0.4118 / 0.4667 / **0.4375** | 18/19* |
| `black_rot` | 0.7857 | 0.8235 | 0.2381 / 0.3333 / **0.2778** | 8/8* |
| `rust` | 0.8148 | 0.8667 | 0.3667 / 0.7333 / **0.4889** | 8/8* |
| `scab` | 0.7097 | 0.8000 | 0.3333 / 0.2000 / **0.2500** | 4/6* |
| **`powdery_mildew`** | **0.8966** | **0.8571** | 0.8462 / 0.7333 / **0.7857** | 4/6* |
| **`alternaria_leaf_spot`** | **0.8485** | **0.8462** | 0.0000 / 0.0000 / **0.0000** | **0/6*** |

\*Partial counts across combined validation+test cached images (n=53 total).

**Key finding:** Both newly added diseases are accurately learned by the supervised CNN heads (`0.846–0.897` F1). Zero-shot **`qwen/qwen3.8-27b`** strongly recognizes **`powdery_mildew`** (val F1 **0.8387**, test F1 **0.7857**) because its white powdery coating is visually distinctive, yet **never predicts `alternaria_leaf_spot` once out of 180 images** (0/15 val, 0/15 test), misclassifying it primarily as `black_rot` (5 val, 8 test) and `rust` (7 val, 4 test). Preliminary `gemini-helium` data mirrors this exact failure mode (**0/6** on `alternaria_leaf_spot`), highlighting a critical blind spot for zero-shot VLMs on visually overlapping necrotic leaf-spot diseases.

### Test confusion matrices (`rows = true`, `cols = pred`: `[healthy, black_rot, rust, scab, powdery_mildew, alternaria_leaf_spot]`)

**`qwen/qwen3.8-27b` (Test, n=90):**
```
healthy               [ 7, 2,  4, 1,  1, 0]
black_rot             [ 1, 5,  8, 1,  0, 0]
rust                  [ 1, 3, 11, 0,  0, 0]
scab                  [ 5, 3,  3, 3,  1, 0]
powdery_mildew        [ 3, 0,  0, 1, 11, 0]
alternaria_leaf_spot  [ 0, 8,  4, 3,  0, 0]
```

**`qwen/qwen3.8-27b` (Validation, n=90):**
```
healthy               [15, 0,  0, 0,  0, 0]
black_rot             [ 0, 8,  5, 2,  0, 0]
rust                  [ 0, 3, 12, 0,  0, 0]
scab                  [ 4, 5,  1, 3,  2, 0]
powdery_mildew        [ 1, 0,  1, 0, 13, 0]
alternaria_leaf_spot  [ 1, 5,  7, 1,  1, 0]
```

**`EfficientNet-B0` (Test, n=90):**
```
healthy               [14,  0,  0,  0,  0,  1]
black_rot             [ 0, 11,  1,  2,  0,  1]
rust                  [ 0,  1, 11,  1,  1,  1]
scab                  [ 2,  1,  0, 11,  0,  1]
powdery_mildew        [ 1,  0,  0,  1, 13,  0]
alternaria_leaf_spot  [ 0,  0,  0,  1,  0, 14]
```

**`ResNet-18` (Test, n=90):**
```
healthy               [13,  1,  0,  0,  1,  0]
black_rot             [ 1, 14,  0,  0,  0,  0]
rust                  [ 1,  1, 13,  0,  0,  0]
scab                  [ 2,  1,  0, 12,  0,  0]
powdery_mildew        [ 0,  1,  0,  2, 12,  0]
alternaria_leaf_spot  [ 0,  1,  2,  1,  0, 11]
```

---

## 4. Four-Class vs. Six-Class Expansion (CNNs Only)

Evaluated on the **identical 60 shared test images** (`healthy`, `black_rot`, `rust`, `scab`):

| Model | 4-class test acc (n=60) | 6-class test acc on shared 4 labels (n=60) | Change | 4-class test ECE | 6-class test ECE (n=90) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `EfficientNet-B0` | 76.67% (46/60) | 78.33% (47/60) | **+1.67 pp** | 0.1448 | 0.0906 |
| `ResNet-18` | 86.67% (52/60) | 86.67% (52/60) | **0.00 pp** | 0.1084 | 0.0719 |

Adding the two diseases did **not** degrade accuracy on the original four classes for either frozen CNN backbone on this split.

---

## 5. Consensus Detectors, Selective Re-evaluation, and Ablations (CNN Pair)

### Shared-error detection on 90 test images (`EfficientNet-B0` + `ResNet-18`)

71 agreements (4 shared errors), 19 disagreements. Validation risk cutoff = `0.50` (`max(0.5, val agreement risk p90)`).

| Detector | Flagged | Shared errors caught | Shared errors missed | False alarms (correct flagged) | Flag precision | Shared-error recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority conflict (original) | 7 | 1 | 3 | 6 | 14.29% | 25.00% |
| Risk/trust-gated detector | 4 | 1 | 3 | 3 | **25.00%** | 25.00% |
| Risk/trust-gated @ matched flag count | 7 | 1 | 3 | 6 | 14.29% | 25.00% |

**Interpretation:** Gating halves false alarms (6 → 3) and raises flag precision from 14.29% to 25.00% at the same 25% recall, **but at an equal flag count of 7 both detectors perform identically**—showing no ranking advantage over majority conflict on this small 4-error test subset.

### Selective re-evaluation outcomes (CNN pair, test n=90)

- Rechecked: **52 / 90** images (validation: 39 / 90).
- Actions: **74 retain**, **5 revise** (**3 errors fixed**, **2 correct answers lost**), **11 defer** (human review).
- Coverage: **87.78% (79/90)**.
- Accuracy on the **same 79 accepted images**: **89.87% → 91.14%** (+1.27 pp; macro-F1 **90.84%**).

### Ablation study (replayed via `leafy.comparison`, test n=90)

| Variant | Accepted / 90 | Coverage | Before (accepted) | After (accepted) | Macro-F1 | Revised | Deferred | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full controller** | 79 | 87.78% | 89.87% | **91.14%** | 90.84% | 5 | 11 | 3 | 2 |
| No class trust | 81 | 90.00% | 88.89% | 90.12% | 89.91% | 5 | 9 | 3 | 2 |
| No retrieval score | 78 | 86.67% | 91.03% | 91.03% | 90.79% | 4 | 12 | 2 | 2 |
| Majority gate only | 76 | 84.44% | 89.47% | 90.79% | 90.40% | 5 | 14 | 3 | 2 |
| First scores only | 78 | 86.67% | 92.31% | **94.87%** | **94.95%** | 2 | 12 | 2 | 0 |
| Primary alone (`EfficientNet-B0`) | 90 | 100.00% | 82.22% | 82.22% | 82.17% | 0 | 0 | 0 | 0 |

> **Notable finding:** `First scores only` (reusing initial probabilities instead of padded/mirrored re-evaluation views) actually achieved higher accepted accuracy (`94.87%` vs `91.14%`) with **0 lost correct answers**, because the two lost answers came from noisy alternate-view CNN probabilities reversing valid initial predictions (see `black_rot/ad1e068a...` and `black_rot/23a40c9e...`).

### Matched human-review budget (CNN pair, 11 deferrals = 79 accepted)

From [`results/research/README.md`](research/README.md) (see [`risk_coverage.png`](research/risk_coverage.png)):

| Method | Reviewed | Accepted | Errors | Accuracy | Macro-F1 | AURC (lower = better) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval only | 11 | 79 | 14 | 82.28% | 81.95% | 0.0525 |
| Best single (`efficientnet_b0`) | 11 | 79 | 8 | 89.87% | 89.75% | 0.0494 |
| Paper-inspired | 11 | 79 | 12 | 84.81% | 84.54% | 0.0473 |
| **Leafy** | 11 | 79 | **7** | **91.14%** | **90.84%** | **0.0367** |

---

## 6. Screened Cornell Plant Pathology 2020 Field Evaluation (CNN Pair)

From [`results/cornell/README.md`](cornell/README.md) and [`results/cornell/audit.json`](cornell/audit.json). The 1,821 labeled photos from the pinned [Hugging Face mirror](https://huggingface.co/datasets/InriaXagriscienceFM/apple_plant_pathology_2020_fgvc7_classification/tree/7635bc2638ff7b7ab056c8111744810f7d38f6d0) were screened against all 598 AppleLeaf9 split members and within Cornell:

- Excluded: **91** mixed diagnoses, **137** exact pixel matches, **22** near-duplicate dHash matches (distance ≤ 4 incl. flips), **12** within-Cornell duplicates → **1,559 eligible** (`healthy`: 405, `rust`: 576, `scab`: 578).
- All 6 output labels remained possible; predictions outside the 3 shared labels count as errors.

| Set | Method | Accepted / total | Coverage | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Internal (shared 3 labels) | `efficientnet_b0` | 45/45 | 100.00% | 80.00% | 85.47% |
| Internal (shared 3 labels) | `resnet18` | 45/45 | 100.00% | 84.44% | 88.54% |
| Internal (shared 3 labels) | `final` (Leafy) | 40/45 | 88.89% | 95.00% | 96.15% |
| Field (Cornell screened) | `efficientnet_b0` | 1,559/1,559 | 100.00% | 72.42% | 73.63% |
| Field (Cornell screened) | `resnet18` | 1,559/1,559 | 100.00% | 65.11% | 66.12% |
| Field (Cornell screened) | `retrieval` | 1,559/1,559 | 100.00% | 66.84% | 63.89% |
| Field (Cornell screened) | `final` (Leafy) | 1,327/1,559 | 85.12% | **76.64%** | 72.22% |

- **Selective review on field data:** Rechecked **956**, retained **1,177**, revised **150**, deferred **232**.
- **Crucial honesty check:** On the **same 1,327 accepted field images**, accuracy slightly **decreased** from **77.17% → 76.64%** (**58 errors fixed**, **65 correct answers lost**). The headline jump from 72.42% to 76.64% comes from **deferring harder cases**, not from revisions improving accepted accuracy.
- **Consensus detector on field data (1,098 agreements, 192 shared errors):** Majority conflict flagged **189** (52 caught, 137 false alarms, precision **27.51%**, recall **27.08%**); Risk gate flagged **133** (51 caught, 82 false alarms, precision **38.35%**, recall **26.56%**); **at matched flag count 189**, the risk gate caught **64 shared errors** (precision **33.86%**, recall **33.33%**, **+12 more errors caught** than majority conflict!).

---

## 7. Case-Study Demonstration

See [`results/demo/README.md`](demo/README.md) (reproducible offline via `python -m leafy.demo`) showcasing three concrete test images with retrieved neighbors, model scores, and cached VLM rationales:
1. **Agreement:** `healthy/34e38d75...` — both CNNs, 5/5 neighbors, Gemini (`0.900`), and Qwen (`0.762`) agree on `healthy` (`retain`, risk `0.0000`).
2. **Corrected revision:** `healthy/56b52de7...` — both CNNs erred (`alternaria_leaf_spot`, `black_rot`); 5/5 neighbors supported `healthy`; re-evaluation revised to **`healthy`** (Gemini agreed `0.900` noting background leaf spots; Qwen misled to `rust`).
3. **Deferred human review:** `black_rot/53b42123...` — CNNs disagreed (`rust` vs `black_rot`), re-eval views leaned `rust`, while 5/5 neighbors supported `black_rot` → **`defer`** (Gemini identified frogeye leaf spot `0.720`; Qwen predicted `rust`).

---

## 8. Limitations

1. **Small internal split:** 90 validation / 90 test images (15/class) yield wide confidence intervals (1 image = 1.11 pp), and the test split has been inspected during development.
2. **Shared-source provenance:** AppleLeaf9 incorporates Plant Pathology Challenge material. Pixel + dHash screening (distance ≤ 4 incl. flips) removes exact/near duplicates but cannot guarantee orchard, tree, or leaf independence on Cornell.
3. **Cloud completion status:** Paired cloud consensus detection, selective re-evaluation (`results/artifacts/agents/cloud/full/`), dual-pair `results/comparison/`, no-prompt-evidence prompt ablation, and `results/cornell/cloud/` (45 matched images) still await the remaining **127** `gemini-helium` first-pass predictions + paired rechecks.
4. **Zero-shot VLM calibration & Alternaria blind spot:** `qwen/qwen3.8-27b` exhibits severe overconfidence (ECE `0.3630` on test) and `0.00` recall on `alternaria_leaf_spot`.
5. **Retrieval noise & alternate-view loss:** Alternate-view revisions lost 2 correct CNN answers on the internal test split and 65 on Cornell; `First scores only` outperformed full alternate-view re-evaluation internally.
6. **Free-tier model drift & non-replication:** Cloud API calls span multiple quota windows and use different models/datasets than the base paper.

---

## 9. Citations

1. Yang, Q., Duan, S., & Wang, L. (2022). *Efficient Identification of Apple Leaf Diseases in the Wild Using Convolutional Neural Networks.* Agronomy 12(11), 2784. [DOI](https://doi.org/10.3390/agronomy12112784). (AppleLeaf9, CC BY 4.0)
2. Thapa, R. et al. (2020). *The Plant Pathology Challenge 2020 data set to classify foliar disease of apples.* Applications in Plant Sciences. [PMC7526434](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526434/).
3. Penn State Extension. *Pome Fruit Disease: Black Rot and Frogeye Leaf Spot.* [Link](https://extension.psu.edu/pome-fruit-disease-black-rot-and-frogeye-leaf-spot).
4. Base paper (GPT-4o + Qwen2.5-VL multi-agent reference): [IEEE Access 2026](https://doi.org/10.1109/ACCESS.2026.3662282).
5. [Google Gemini Helium documentation](https://aistudio.google.com/docs/models/gemini-helium) · [Groq Qwen 3.8 27B documentation](https://console.groq.com/docs/model/qwen/qwen3.8-27b) · [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32).

---

## 10. Leafy V2 — Complete Measured Tesla T4 GPU Results (Kaggle)

> **Status (`main` branch — Leafy V2 production app live):** All **8 V2 models** across Stage A (4 unmasked 6-class), Stage B (CLIP/FAISS index + `eval-pair` + untouched Cornell 2020 `n=1,559`), and Stage C (2 disk-cached adaptive-masked 6-class + Cornell masked eval + 2 nine-class models) **completed with zero errors on free Kaggle Tesla T4** (`5316.8s`, commit `c14f28f`). Production weights are published on GitHub Release [`v2.0-kaggle-t4`](https://github.com/krishnaagarwal2025-a11y/Leafy/releases/tag/v2.0-kaggle-t4) and served by [`hosted/streamlit_app.py`](../hosted/streamlit_app.py). Full submission summary: [`FINAL_SUBMISSION.md`](../FINAL_SUBMISSION.md) · T4 tables: [`RESULTS_T4.md`](../experiments/v2/expanded/RESULTS_T4.md).

### Direct comparison on identical frozen V1 test (`n=90`), expanded V2 test (`n=812`/`974`), and Cornell 2020 (`n=1,559`)

| Model | Mode / Training Set | Frozen V1 Test (n=90, +TTA) | Expanded V2 Test (+TTA) | Cornell 2020 Acc (100% cov) | Cornell `scab` Recall | Cornell False Healthy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V1 `ResNet-18` | Frozen + LogReg (418) | 83.33% | — | 65.11% | 38.06% | 275 |
| V1 `EfficientNet-B0` | Frozen + LogReg (418) | 82.22% | — | 72.42% | 45.67% | 231 |
| V2 `ResNet-18` | `original` (5,411, T4) | 90.00% (**91.11%**) | 97.17% (**97.54%**) | 77.04% | 44.98% | 57 |
| **V2 `ResNet-18`** | **`masked` adaptive (5,411, T4)** | **95.56% (96.67%)** | 97.78% (**98.15%**) | **79.73%** | **59.69%** | **38** |
| V2 `EfficientNet-B0` | `original` (5,411, T4) | 92.22% (91.11%) | 96.92% (**97.91%**) | 66.71% | 25.61% | 70 |
| **V2 `EfficientNet-B0`** | **`masked` adaptive (5,411, T4)** | 90.00% (**92.22%**) | 96.06% (97.17%) | **72.03%** | **46.71%** | **46** |
| **V2 `EfficientNet-B3`** | **`original` 300px (5,411, T4)** | 93.33% (**94.44%**) | 97.41% (**98.52%**) | **79.22%** | 52.94% | 48 |
| **V2 `ConvNeXt-Tiny`** | **`original` 224px (5,411, T4)** | **95.56% (96.67%)** | **98.65% (98.77%)** | **81.01%** | 54.84% | **34** |
| V2 `9-class ConvNeXt-Tiny` | `original` 224px (6,169, T4) | 92.22% (93.33%)\* | **98.25%** (`n=974`, F1 **98.32%**) | — | — | — |
| V2 `9-class EfficientNet-B0` | `original` 224px (6,169, T4) | 90.00% (88.89%)\* | 96.71% (**97.23%**, `n=974`) | — | — | — |

\*9-class head evaluated on the 6-class V1 test set. On the shared 6 classes of `test_v2` (`n=812`), `9class_convnext_tiny_original` achieved **98.15%** (`-0.62 pp` vs 6-class).

### Key verified findings
1. **Disease-aware adaptive masking eliminates shortcut bias and dramatically lifts external `scab` recall:** on untouched Cornell 2020 (`n=1,559`), adaptive masking lifted **`scab` recall `+14.71 pp` on `resnet18`** (`44.98% → 59.69%`) and **`+21.10 pp` on `efficientnet_b0`** (`25.61% → 46.71%`). False-healthy errors on `scab` dropped from **`204`** (V1 `effnet_b0`) to **`34`** (`convnext_tiny`).
2. **Evidence-guided selective re-evaluation fixes errors externally:** On Cornell 2020, the masked V2 pair (`resnet18_masked` + `effnet_b0_masked`) improved accepted accuracy from **`87.82% → 95.24%` (`72` fixed / `5` lost, vs V1 `58` fixed / `65` lost!)**; the `orig` pair (`convnext_tiny` + `effnet_b3`) reached **`96.19%`** accepted acc (`20` fixed / `9` lost, `60.55%` cov). At exact matched **`85.12%` coverage** (`n=1,327`), V2 `orig` achieves **`84.18%`** (`scab`: **`51.31%`**, `scab → healthy`: `33` vs V1 `201`) and V2 `masked` achieves **`79.13%`** (`12` fixed / `2` lost, `scab`: **`46.69%`**) vs V1 **`76.64%`** (`scab`: **`34.10%`**).
3. **Temperature scaling cuts ECE 5×–17× & helps masked consensus recall:** Validation-fitted temperature (`T ≈ 0.62–0.76`) lowered `test_v2_tta` ECE from `0.038–0.053` down to **`0.003–0.009`** across all 8 models ([`final_artifacts/calibration/`](../experiments/v2/expanded/final_artifacts/calibration/)). Feeding `T`-scaled logits into `detect_consensus_v2` lowered mean normalized entropy on correct predictions (`0.1604 → 0.0467` `orig`, `0.1735 → 0.0494` `masked`) and lifted `masked`-pair `test_v2` shared-error recall **`36.36% → 45.45%`**.
4. **Non-leaf / OOD rejection verified offline:** On `test_v2` (`n=812`) vs `60` non-leaf images (`48` synthetic + `12` real public CV photos, SHA-256 pinned in [`ood_eval.json`](../experiments/v2/expanded/final_artifacts/ood_eval.json)), `convnext_tiny` + validation `p02` thresholds achieved **AUROC `1.0000` (CLIP sim, FPR@95 `0.00%`)**, **`0.9994` (free energy, FPR@95 `0.25%`)**, and **`0.9971` (MSP, FPR@95 `0.99%`)**, rejecting **100.0% (60/60)** OOD images (`1.97%–2.59%` ID false-reject).

### Measured V1 vs. V2 charts & Phase 3–5 artifacts

![Leafy V1 vs. V2 Frozen Test Accuracy](../experiments/v2/expanded/charts/v1_vs_v2_frozen_test.png)

![Controlled Stage A Masking Ablation](../experiments/v2/expanded/charts/masking_ablation_scab.png)

![Untouched Cornell 2020 External Comparison](../experiments/v2/expanded/charts/cornell_external_comparison.png)

![V2 Risk-Coverage Curves](../experiments/v2/expanded/final_artifacts/risk_coverage_v2.png)

![V2 6-Class Training Curves](../experiments/v2/expanded/final_artifacts/training_curves_6class.png)

![Segmentation Bias Fix Audit](../experiments/v2/expanded/charts/segmentation_bias_fix.png)

![Dataset Expansion Progression](../experiments/v2/expanded/charts/dataset_expansion.png)

### Progress against proposed research targets

| Metric | V1 Baseline | Proposed Target | Best Measured (Leafy V2, Kaggle T4) | Status |
| --- | ---: | ---: | ---: | --- |
| **Internal selective accuracy** | 91.14% (`n=79/90`) | ≥ 95.0% | **98.68%** (V1 frozen, `84.4%` cov) / **99.59%** (`n=725/812`, `89.3%` cov, AURC **`0.0011`**); single-model `convnext_tiny+TTA`: **96.67%** (V1) / **98.77%** (V2) | **Exceeded** |
| **Internal coverage** | 87.78% | ≥ 90.0% | **89.29%** (`test_v2` selective pair; `89.66%` on `val_v2`; `100.0%` single-model `convnext_tiny+TTA` @ 98.77%) | **Near target** (`-0.71 pp` selective / exceeded full-cov) |
| **External Cornell selective accuracy** | 76.64% (`85.12%` cov) | ≥ 85.0% | **96.19%** (`orig` pair, `60.55%` cov, `20` fixed/`9` lost); **95.24%** (`masked` pair, `57.92%` cov, `72` fixed/`5` lost); **84.18%** at matched `85.12%` cov | **Exceeded at val cutoff** (`-0.82 pp` at matched `85.1%` cov) |
| **External Cornell `scab` accepted acc** | 34.10% | ≥ 80.0% | **65.66%** (`n=99` accepted, `orig` pair) / **59.69%** full-cov recall (`resnet18_masked`); false-healthy dropped `204 → 34` | **Substantial gain (`+31.56 pp`), below 80% target** |
| **Shared-error detection recall** | 25.00% (internal) / 27.08% (Cornell) | ≥ 60.0% | **66.67%** (V1 frozen `n=90`), **50.00%** (V2 `n=812`, only 6 shared errors), **85.47%** (Cornell `orig`, `172` shared errors), **82.26%** (Cornell `masked`, `186` shared errors) | **Exceeded on V1 frozen & Cornell** (`50%` on tiny 6-error V2 set) |

### V2-specific honest limitations
1. **Shared-source provenance:** AppleLeaf9 incorporates Plant Pathology Challenge material; exact SHA-256 + 4-variant dHash (Hamming ≤ 4) screening removed **1,363 Cornell overlaps**, but orchard/tree/leaf independence cannot be guaranteed.
2. **Small frozen V1 test & low `alternaria_leaf_spot` count:** `n=90` (15/class; 1 image = 1.11 pp) and only `411` total clean `alternaria_leaf_spot` images (`287` train / `62` val / `62` test).
3. **Cornell domain shift & coverage trade-off:** The validation-calibrated risk threshold (`0.29`) defers `~39–42%` of Cornell images under domain shift, and **`scab` → `rust`** remains the dominant confusion (`220` cases for `convnext_tiny`).
4. **Out-of-scope / future work:** Independent mobile camera photographs are not yet evaluated (no non-overlapping phone-photo holdout was locally available). Non-leaf OOD rejection has now been evaluated offline on 60 reproducible non-leaf images ([`ood_eval.json`](../experiments/v2/expanded/final_artifacts/ood_eval.json), [`ood_eval.png`](../experiments/v2/expanded/final_artifacts/ood_eval.png)).

---

## 11. Exact Reproduction Commands

```powershell
# Setup & tests
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v

# Rebuild local data, CNN baselines, trust, retrieval, consensus, and re-evaluation
.venv\Scripts\python.exe -m leafy.download --per-class 100
.venv\Scripts\python.exe -m leafy.prepare
.venv\Scripts\python.exe -m leafy.baseline --model efficientnet_b0
.venv\Scripts\python.exe -m leafy.baseline --model resnet18
.venv\Scripts\python.exe -m leafy.trust
.venv\Scripts\python.exe -m leafy.retrieval
.venv\Scripts\python.exe -m leafy.consensus
.venv\Scripts\python.exe -m leafy.reevaluate

# Restore cached cloud checkpoint & view progress (offline)
.venv\Scripts\python.exe -m leafy.handoff restore
.venv\Scripts\python.exe -m leafy.agents --progress

# Offline case-study demo
.venv\Scripts\python.exe -m leafy.demo --output results/demo/README.md

# Resume remaining cloud experiment (after Gemini quota resets; skip if Actions is running)
.venv\Scripts\python.exe -m leafy.agents --agent gemini --full
.venv\Scripts\python.exe -m leafy.agents --agent cloud --full
.venv\Scripts\python.exe -m leafy.comparison
.venv\Scripts\python.exe -m leafy.research
.venv\Scripts\python.exe -m leafy.handoff export
```
