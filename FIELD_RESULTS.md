# Leafy field results through V2.8

**Keep [V2](https://leafy-apple-diagnosis.streamlit.app/) live.** V2.8 made fewer incorrect calls, but it also delivered 23 fewer correct diagnoses than V2 on the same supported images. No model improved every measure. Development is paused pending research review.

## What the figures mean

The replay covers 437 previously examined uploads. Of these, 412 have supported labels and 25 show unsupported apple mosaic. Coverage is the percentage of supported images receiving a diagnosis. Answer accuracy excludes deferrals. The last column counts desirable deferrals on mosaic. Earlier versions use saved decisions.

| Version | Correct | Wrong | Deferred | Coverage | Answer accuracy | Mosaic deferred |
|---|---:|---:|---:|---:|---:|---:|
| [V2 live](experiments/v2/expanded/README.md) | 90 | 17 | 305 | 26.0% | 84.1% | 24/25 |
| [V2.1](experiments/v21/README.md) | 66 | 13 | 333 | 19.2% | 83.5% | 25/25 |
| [V2.2](experiments/v22/README.md) | 48 | 8 | 356 | 13.6% | 85.7% | 25/25 |
| [V2.3](experiments/v23/README.md) | 103 | 46 | 263 | 36.2% | 69.1% | 10/25 |
| [V2.4](experiments/v24/README.md) | 26 | 2 | 384 | 6.8% | 92.9% | 25/25 |
| [V2.5](experiments/v25/README.md) | 67 | 8 | 337 | 18.2% | 89.3% | 23/25 |
| [V2.6](experiments/v26/README.md) | 59 | 6 | 347 | 15.8% | 90.8% | 24/25 |
| [V2.7](experiments/v27/comparison.md) | 67 | 4 | 341 | 17.2% | 94.4% | 23/25 |
| [V2.8](experiments/v28/README.md) | 67 | 3 | 342 | 17.0% | 95.7% | 24/25 |

## What the experiments established

- V2.3 answered the most photos but made 46 errors and labeled 15 unsupported images. V2.8 achieved the highest accuracy among answers. It correctly diagnosed 67 of 412 supported images overall (16.3%).
- V2.7 added 493 training and 125 validation photos. The [verified Colab checkpoints](experiments/v27/gpu_results.json) reached 58.0% and 61.7% forced classification accuracy on supported uploads before filtering.
- V2.8 kept those CNNs and rebuilt retrieval with 6,869 known and 72 complex reference images. With the new calibration, evidence review increased correct diagnoses from 55 to 67 with three errors in both settings. The OOD gate rejected 133 supported photos, up from 115 in V2.7.
- Of the two added diseases, V2.8 correctly diagnosed 7/10 powdery mildew and 21/60 Alternaria images. It deferred the remainder of those cases. Scab accounted for all three incorrect supported calls.

## Interpretation and records

This regression collection influenced development. PlantDoc generic leaf labels are healthy proxies, and black rot and powdery mildew each have only ten examples. Coverage differs across versions, so accuracy among answers alone cannot establish superiority. A fresh independent evaluation would be needed to substantiate deployment claims.

[Earlier per-image results](experiments/v27/predictions.csv) · [V2.8 per-image results](experiments/v28/predictions.csv) · [Ablations](experiments/v28/metrics.json) · [Handoff](HANDOFF.md)
