# Leafy V2.3 local candidate

The hosted V2 release and scheduled workflows are unchanged. This candidate keeps the two pinned V2.2 CPU CNNs. New examples affect retrieval immediately. The manifest also makes them available for a future CNN training run.

## Data and separation

| New source and class | Candidates | Unavailable | Duplicate screen | Train | Validation |
|---|---:|---:|---:|---:|---:|
| Plant Pathology 2021 scab | 220 | 18 | 52 | 120 | 30 |
| Plant Pathology 2021 rust | 220 | 14 | 181 | 20 | 5 |
| ICAR-CITH Alternaria | 154 | 0 | 31 | 102 | 21 |

The [Plant Pathology source](https://huggingface.co/datasets/timm/plant-pathology-2021) uses single-label images. The [ICAR-CITH archive](https://data.mendeley.com/datasets/gm6mfz8fz6/1) uses the Alternaria folder. See candidates.json for the ordered pool and field.csv for retained source revisions, IDs and SHA-256 checksums. The optional field23 screening script needs the original candidate cache, V2.2 fingerprints and external audit files. Use restore23 for the frozen selection.

Screening excludes known pixel or file matches where hashes are available and rejects perceptual hash distances of six bits or less, including flipped views. References include earlier manifests, Cornell, the previous 437 evaluation images and already retained images. Every fifth retained Plant Pathology image per class goes to validation. CITH holds out the IMG2023102110 time window. Similar photos can escape screening and distinct photos can be rejected. Shared farms, trees and capture sessions remain possible, especially for CITH. Five new rust validation examples give little evidence about rust generalization.

## Rebuild locally

Run from the repository root in the project environment with the V2 release assets, pinned CLIP model and both matching artifacts/v22/cpu checkpoints. Generated caches and weights stay outside Git. The optional --full flag on restore23 fetches original training JPEGs too.

~~~sh
python -m leafy.v2.restore23
python -m leafy.v2.index23
python -m leafy.v2.features23
python -m leafy.v2.calibrate23
python -m unittest discover -s tests -v
streamlit run app.py
~~~

Enable four views and the local V2.3 checkbox. The pipeline verifies the FAISS file, metadata, field manifest and CNN hashes against profile.json. Rebuild and recalibrate together if assets change. Clear derived feature caches when changing preprocessing.

The exact FAISS inner-product index uses normalized 512-dimensional CLIP ViT-B/32 vectors from 5,411 verified V2 release rows, 345 V2.2 training images and 242 V2.3 additions. Each query retrieves five training neighbors. Validation uses 812 original images, 87 from V2.2 and 56 new images. No frozen test examples enter fitting.

## Decision policy

Each fold fits temperatures, predicted-class trust and outlier thresholds on the other four validation folds. The final profile uses all 955 validation images. The original validation data also informed earlier CNN checkpoint selection, so out-of-fold estimates measure controller behavior on familiar sources. Similarity and raw maximum softmax probability use the lower 2% tail, energy the upper 2%. Groups below 30 predictions use pooled values. These are warnings based on known classes, without a guarantee of detecting novel diseases.

Severe outliers, model disagreement and strong opposing neighbors trigger review. Otherwise the score combines confidence, entropy, divergence, trust, neighbor conflict and outlier warnings. This score is a ranking heuristic. Each predicted class gets a cutoff from 0.01 through 0.25 maximizing issued answers with at most 2% observed error on the fitting subset. Ties use the smallest cutoff. A cutoff of zero always defers. The controller never changes the class to an alternative diagnosis.

After freezing the profile, python -m leafy.v2.regression23 replays prior uploads using ../output/Leafy22-predictions.csv, original local images and artifacts/compare22/new*.json four-view logits. This optional replay requires the earlier local audit bundle. It writes aggregate regression.json and local artifacts/v23/regression.csv. These are previously examined uploads, including PlantDoc proxy labels. They cannot establish independent field accuracy.

## Results and release decision

**Keep V2 live.** V2.3 reduced deferrals but increased wrong calls. In five-fold controller validation, 849 of 855 issued answers were correct (99.3% at 89.5% coverage). On the 56 new validation images alone, 28 of 30 were correct at 53.6% coverage. The high pooled result obscures the drop on unfamiliar sources.

| Replay subset | V2.2 correct / wrong / deferred | V2.3 correct / wrong / deferred |
|---|---:|---:|
| Prior supported uploads | 37 / 2 / 106 | 77 / 3 / 65 |
| PlantDoc | 11 / 6 / 250 | 26 / 43 / 198 |
| Supported total | 48 / 8 / 356 | 103 / 46 / 263 |
| Unsupported mosaic | 0 / 0 / 25 | 0 / 15 / 10 |

Supported coverage rose from 13.6% to 36.2%. Accuracy among answers fell from 85.7% to 69.1%. The 2% fitting target did not transfer. For unsupported images, deferral is the desired outcome. The separate replay breakdown in regression.json uses the prior170 key for only the 145 supported cases.

| True class | V2.2 correct / wrong / deferred | V2.3 correct / wrong / deferred | V2.3 cutoff when predicted |
|---|---:|---:|---:|
| Healthy | 6 / 1 / 137 | 3 / 9 / 132 | 0.10 |
| Black rot | 9 / 0 / 1 | 9 / 0 / 1 | 0.23 |
| Rust | 9 / 3 / 79 | 20 / 19 / 52 | 0.22 |
| Scab | 4 / 3 / 90 | 11 / 18 / 68 | 0.25 |
| Powdery mildew | 2 / 0 / 8 | 9 / 0 / 1 | 0.25 |
| Alternaria | 18 / 1 / 41 | 51 / 0 / 9 | 0.23 |

Next, collect a separate calibration set with unsupported diseases and difficult field backgrounds, expand rust across independent orchards and evaluate a new policy on untouched sources. Keep these replay images out of tuning. Compare any future CNN fine-tuning against this frozen retrieval-only expansion.
