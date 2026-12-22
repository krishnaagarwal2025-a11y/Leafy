# Leafy Case-Study Demonstration

Three verified test-set examples from the completed **6-class CNN selective re-evaluation**
(`efficientnet_b0` primary + `resnet18`, training-only CLIP ViT-B/32 + FAISS retrieval),
annotated with the cached zero-shot cloud VLM predictions and rationales (`gemini-helium` and `qwen/qwen3.8-27b`).

Reproduce offline (no API keys required):

```powershell
python -m leafy.demo
python -m leafy.demo --output results/demo/README.md
```

> **Status note:** Full paired cloud selective re-evaluation awaits the remaining `gemini-helium`
> first-pass images. Actions, risk scores, and trust values below come from the completed CNN controller;
> cloud model scores and rationales are their cached first-pass outputs on the exact same test images.

## 1. Agreement

- **Image (`test`):** `healthy/34e38d75a90a9fad7962a9401dd650e639fd7bcc.jpg`
- **Ground truth:** `healthy`
- **CNN first pass:** `efficientnet_b0` → `healthy` (val trust `0.842`), `resnet18` → `healthy` (val trust `0.625`)
- **Controller:** status `unflagged_agreement` · revisited `False` · risk `0.0000` · action **`retain`** · initial `healthy` → final **`healthy`**
- **Weighted retrieval support:** `healthy`: 1.000

### Retrieved Training Neighbors (Top-5, CLIP ViT-B/32 cosine similarity)

| Rank | Label | Cosine similarity | Training image |
| ---: | --- | ---: | --- |
| 1 | `healthy` | 0.9716 | `healthy/8647884bed5d9a463d817982b52f930eb285742b.jpg` |
| 2 | `healthy` | 0.9652 | `healthy/f9b1d03f44bfcea1c15bafd1b169c73850aa770c.jpg` |
| 3 | `healthy` | 0.9594 | `healthy/f991acd0c5625fde7f304df8ffd65c5090242691.jpg` |
| 4 | `healthy` | 0.9514 | `healthy/b36fa4773e996a53a82a47e50fcfc5cc08e8fc7f.jpg` |
| 5 | `healthy` | 0.9486 | `healthy/366c3d2edf948890aeda8b2cdaee089c4ebd3f36.jpg` |

### Model Scores and Cloud Rationales

- **`gemini-helium` (first pass):** `healthy` (conf `0.900`; top scores: `healthy`: 0.900, `black_rot`: 0.020, `rust`: 0.020)
  - *Rationale:* The leaf is predominantly green and vibrant with only minor, negligible yellowing and a couple of tiny specks, showing no significant lesions or fungal growth characteristic of the listed diseases.
- **`qwen/qwen3.8-27b` (first pass):** `healthy` (conf `0.762`; top scores: `healthy`: 0.762, `black_rot`: 0.048, `rust`: 0.048)
  - *Rationale:* The leaf appears generally healthy with vibrant green coloration and no significant lesions, spots, or discoloration typical of diseases like rust, scab, or black rot.

## 2. Corrected revision

- **Image (`test`):** `healthy/56b52de779041eeb4fc4e5251efeb5c2968eb0a9.jpg`
- **Ground truth:** `healthy`
- **CNN first pass:** `efficientnet_b0` → `alternaria_leaf_spot` (val trust `0.933`), `resnet18` → `black_rot` (val trust `0.812`)
- **Controller:** status `disagreement` · revisited `True` · risk `0.8731` · action **`revise`** · initial `alternaria_leaf_spot` → final **`healthy`**
- **Weighted retrieval support:** `healthy`: 1.000

### Retrieved Training Neighbors (Top-5, CLIP ViT-B/32 cosine similarity)

| Rank | Label | Cosine similarity | Training image |
| ---: | --- | ---: | --- |
| 1 | `healthy` | 0.9439 | `healthy/86c40456a9ee2df334df33987f3b94be4250e3a6.jpg` |
| 2 | `healthy` | 0.9397 | `healthy/16bea22ae44ad6d7c354c91a6550d014c029015f.jpg` |
| 3 | `healthy` | 0.9335 | `healthy/dd31f86e78e0f1118cb65d9c08eabc278a7ff726.jpg` |
| 4 | `healthy` | 0.9293 | `healthy/1c709620e0f80d2428c35e08467405db96c6968a.jpg` |
| 5 | `healthy` | 0.9266 | `healthy/d3ae245bcbae58b465c3c483586b983e6b255331.jpg` |

### Model Scores and Cloud Rationales

- **`efficientnet_b0` re-eval mean:** `healthy`: 0.993, `alternaria_leaf_spot`: 0.007, `rust`: 0.000
- **`resnet18` re-eval mean:** `healthy`: 0.618, `black_rot`: 0.237, `alternaria_leaf_spot`: 0.133
- **`gemini-helium` (first pass):** `healthy` (conf `0.900`; top scores: `healthy`: 0.900, `black_rot`: 0.040, `rust`: 0.020)
  - *Rationale:* The primary leaf held by the hand is uniformly dark green with no visible lesions, spots, or fungal growth, although an adjacent leaf in the lower foreground shows a few small brown spots.
- **`qwen/qwen3.8-27b` (first pass):** `rust` (conf `0.650`; top scores: `rust`: 0.650, `healthy`: 0.100, `black_rot`: 0.100)
  - *Rationale:* The leaves exhibit distinct reddish-brown spots with slightly raised, orange centers on the upper surface, which are characteristic signs of rust infection.

## 3. Deferred human review

- **Image (`test`):** `black_rot/53b421231a1e8fc94e6a6904b32d3d8f6eefc4f6.jpg`
- **Ground truth:** `black_rot`
- **CNN first pass:** `efficientnet_b0` → `rust` (val trust `0.875`), `resnet18` → `black_rot` (val trust `0.812`)
- **Controller:** status `disagreement` · revisited `True` · risk `0.5838` · action **`defer`** · initial `rust` → final **`(deferred to human review)`**
- **Weighted retrieval support:** `black_rot`: 1.000

### Retrieved Training Neighbors (Top-5, CLIP ViT-B/32 cosine similarity)

| Rank | Label | Cosine similarity | Training image |
| ---: | --- | ---: | --- |
| 1 | `black_rot` | 0.9624 | `black_rot/1064a68b7c71cf9fd4aff2f3f5363cf8e6c7ef09.jpg` |
| 2 | `black_rot` | 0.9606 | `black_rot/84610b91c8594c27fbf8cbb3ec0516d1fc909f13.jpg` |
| 3 | `black_rot` | 0.9545 | `black_rot/654912f205bda47606b3ec9c5a3733a5eccff6e4.jpg` |
| 4 | `black_rot` | 0.9542 | `black_rot/a77c9f5d6399419dcc82148f6647faf6dbcb953e.jpg` |
| 5 | `black_rot` | 0.9483 | `black_rot/c5c36aa15b9e828553a86dae077c4379f6bef3bd.jpg` |

### Model Scores and Cloud Rationales

- **`efficientnet_b0` re-eval mean:** `rust`: 0.746, `black_rot`: 0.105, `scab`: 0.072
- **`resnet18` re-eval mean:** `rust`: 0.569, `scab`: 0.206, `healthy`: 0.106
- **`gemini-helium` (first pass):** `black_rot` (conf `0.720`; top scores: `black_rot`: 0.720, `alternaria_leaf_spot`: 0.170, `rust`: 0.050)
  - *Rationale:* The leaf displays multiple small, circular to irregular brown lesions with slightly darker margins characteristic of frogeye leaf spot caused by black rot.
- **`qwen/qwen3.8-27b` (first pass):** `rust` (conf `0.700`; top scores: `rust`: 0.700, `black_rot`: 0.100, `healthy`: 0.050)
  - *Rationale:* The leaf exhibits distinct, small, reddish-brown spots on the upper surface, which are characteristic of rust infection in apple trees.

