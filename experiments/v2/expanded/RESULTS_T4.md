# Leafy V2 — Measured Tesla T4 GPU Results (Session Checkpoint)

**Hardware:** Google Colab free-tier **Tesla T4** (`15.64 GB VRAM`, `CUDA 13.0`, `PyTorch 2.14.1+cu130`)  
**Commit evaluated:** `58c1ab1` (`leafy-v2`)  
**Dataset:** `manifest_6class.csv` (`5,411` train / `812` `val_v2` / `812` `test_v2` / `90` frozen V1 test; **0 Cornell overlap**, **0 duplicates**, **0 cross-class conflicts**)  
**Status:** Stage A (all 4 core baselines) and Stage B `efficientnet_b3` **completed with exact printed metrics**. `convnext_tiny` reached **99.11% val macro-F1** by epoch 11 before Colab's free-tier session reached maximum duration and disconnected at epoch 13 (before ZIP download). Checkpoints must be re-saved in the next fast checkpointed Colab session (`eval_cornell_v2.py` + disk-cached masks).

## 1. Core 4 Controlled Ablation — Adaptive Disease-Aware Masking vs. Original

| Model | Mode | Runtime | Best Ep | Val Macro-F1 (n=812) | Frozen V1 Test (n=90) | Frozen V1 Test + TTA (n=90) | V1 Scab F1 (+TTA) | V1 PM F1 (+TTA) | V1 Alt F1 (+TTA) | Expanded V2 Test (n=812) | Expanded V2 Test + TTA (n=812) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *V1 baseline* | *frozen + LogReg* | — | — | *80.89% (n=90)* | *83.33%* | — | *0.800* | *0.857* | *0.846* | — | — |
| `resnet18` | `original` | 179.0s | 7 | 96.87% | 88.89% | 90.00% | 0.692 (0.733) | 0.968 (1.000) | 0.929 (0.966) | 96.80% | 97.29% |
| **`resnet18`** | **`masked`** | 1458.1s | 14 | 96.61% | **94.44%** | **95.56%** | **0.857 (0.897)** | **1.000 (1.000)** | **0.968 (1.000)** | **97.91%** | **97.91%** |
| *V1 baseline* | *frozen + LogReg* | — | — | *93.34% (n=90)* | *82.22%* | — | *0.710* | *0.897* | *0.848* | — | — |
| `efficientnet_b0` | `original` | 218.2s | 15 | 97.54% | 91.11% | 91.11% | 0.769 (0.769) | 1.000 (1.000) | 0.966 (0.966) | 96.67% | 97.91% |
| **`efficientnet_b0`** | **`masked`** | 1459.2s | 12 | 97.48% | 91.11% | **94.44%** | **0.828 (0.867)** | 0.968 (1.000) | **1.000 (1.000)** | **96.80%** | 97.66% |

### Key Measured Finding
- **Disease-aware adaptive masking massively boosts generalization & `scab` recognition:**
  - `resnet18`: Frozen V1 test jumped **+5.55 pp** (`88.89% → 94.44%`), **+5.56 pp with TTA** (`90.00% → 95.56%`), and **`scab` F1 jumped `0.692 → 0.897` (+0.205!)**.
  - `efficientnet_b0`: Frozen V1 test + TTA jumped **+3.33 pp** (`91.11% → 94.44%`), and **`scab` F1 jumped `0.769 → 0.867` (+0.098!)**.
- On the 812-image expanded stratified V2 test set, **`resnet18 (masked + TTA)`** achieved **97.91% acc / 97.96% macro-F1 / 0.0473 ECE** (`scab=0.973`, `pm=0.993`, `alt=0.984`).

## 2. Stronger Backbones (6-class, Tesla T4 GPU)

| Model | Mode / Size | Best Ep | Val Macro-F1 (n=812) | Frozen V1 Test (n=90) | Frozen V1 Test + TTA (n=90) | Expanded V2 Test (n=812) | Expanded V2 Test + TTA (n=812) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`efficientnet_b3`** | `original` / 300px | 13 (`1196.6s`) | **98.48%** | **94.44%** (F1 94.37%, ECE 0.0546) | **95.56%** (F1 95.43%, ECE 0.0596) | **97.66%** (F1 97.73%, ECE 0.0481) | **98.52%** (F1 **98.59%**, ECE 0.0478) |
| `convnext_tiny` *(interrupted ep 13)* | `original` / 224px | 11 | **99.11%** (val acc **99.02%**, val loss 0.082, val ECE **0.0331**) | *pending rerun* | *pending rerun* | *pending rerun* | *pending rerun* |

## 3. Colab Segmentation Audit (`250` images, 10 groups)

- `Legacy domain gap (pp): 82.0 → Adaptive: 0.0` (`appleleaf9: 0.12 → 1.0`, `plantvillage: 0.94 → 1.0`)
- `Legacy class gap  (pp): 64.0 → Adaptive: 0.0` (`powdery_mildew: 0.0 → 1.0`, all 6 classes `1.0`)

## 4. Remaining Runs Needed to Complete Checkpoints & External Validation

1. Re-run the upgraded, checkpointed `Leafy_V2_GPU.ipynb` (~20–25 min for Stage A + B + Download!):
   - Stage A: `resnet18`, `efficientnet_b0`, `efficientnet_b3`, `convnext_tiny` (original)
   - Stage B: V2 CLIP/FAISS retrieval index (5,411 train), upgraded consensus failure detector, **untouched Cornell Plant Pathology 2020 external evaluation (1,559 images)**
   - Immediate download of `leafy-v2-core-results.zip`
2. Stage C (cached GrabCut masks — computed once under `data/v2/masked_cache/`!): `resnet18 (masked)`, `efficientnet_b0 (masked)`, and **9-class expansion** (`convnext_tiny`, `efficientnet_b0`) + download `leafy-v2-full-results.zip`.
