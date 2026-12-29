# Leafy V2.5 | Four-view field replay

**Keep V2 live.** V2.5 answered 75 of 412 supported uploads, up from 28 with V2.4. It recovered 42 correct answers from previous deferrals, lost one correct answer, deferred both previous errors and introduced eight new errors. Of those eight, seven predicted Alternaria. Both mistaken mosaic calls also predicted Alternaria. Recheck confusing scab, rust and mosaic lesions on a separate field set before considering deployment.

## Matched comparison

The same 437 photos comprise 145 earlier supported uploads, 267 PlantDoc images and 25 unsupported mosaic cases. Coverage is the fraction of supported images answered. Accuracy divides correct calls by issued diagnoses. Mosaic review is desirable and counted separately.

| Pipeline | Correct | Wrong | Deferred | Coverage | Accuracy issued | Mosaic deferred |
|---|---:|---:|---:|---:|---:|---:|
| V2 | 90 | 17 | 305 | 26.0% | 84.1% | 24/25 |
| V2.1 | 66 | 13 | 333 | 19.2% | 83.5% | 25/25 |
| V2.2 | 48 | 8 | 356 | 13.6% | 85.7% | 25/25 |
| V2.3 | 103 | 46 | 263 | 36.2% | 69.1% | 10/25 |
| V2.4 single view | 26 | 2 | 384 | 6.8% | 92.9% | 25/25 |
| V2.4 gate, four views | 25 | 0 | 387 | 6.1% | 100.0% | 25/25 |
| V2.5 gate, single view | 69 | 9 | 334 | 18.9% | 88.5% | 23/25 |
| **V2.5 gate, four views** | **67** | **8** | **337** | **18.2%** | **89.3%** | **23/25** |

The revised references and gate drove the reduction in deferrals. With the new gate, TTA produced two fewer correct diagnoses and one fewer error on aggregate. No evidence here establishes a general accuracy improvement. Of 337 supported deferrals, 115 came from the OOD screen, 91 from model disagreement and 131 from insufficient confidence.

| Reference class | V2.4 correct | V2.5 correct | V2.5 wrong | V2.5 deferred |
|---|---:|---:|---:|---:|
| Healthy | 5 | 10 | 1 | 133 |
| Black rot | 3 | 4 | 0 | 6 |
| Rust | 3 | 9 | 3 | 79 |
| Scab | 1 | 3 | 4 | 90 |
| Powdery mildew | 3 | 4 | 0 | 6 |
| Alternaria | 11 | 37 | 0 | 23 |

The earlier supported group received 54 correct calls and no wrong calls. PlantDoc received 13 correct calls and eight wrong calls, with 246 deferrals. Its generic apple leaf class is a proxy for healthy. These are previously examined examples. Shared capture sources, proxy labels and small class counts limit generalization. The 437 photos were excluded from threshold fitting.

## Reference policy and calibration

The original Leafy label mapping groups Frogeye leaf spot with black rot, consistent with [Penn State Extension](https://extension.psu.edu/pome-fruit-disease-black-rot-and-frogeye-leaf-spot). V2.5 appends the 42 screened Frogeye training embeddings to the 6,334 known photos and rebuilds the negative bank using only 72 complex training images. This changes retrieval only. The V2.4 CNN weights, temperatures, data splits and historical predictions are preserved. The 11 Frogeye and 18 complex validation cases stay outside calibration and both reference banks.

The peak score is the nearest known CLIP cosine. The margin compares mean top-three known and complex similarities. For each score the warning threshold averages the fifth percentiles on 812 original and 228 field validation images, weighting each group equally. The hard similarity floor uses the lower first percentile of the two groups. Reject a negative margin, a peak below the hard floor, or both warnings together. One warning raises the required confidence from 90% to 98%. Both classifiers must agree. These confidence cutoffs are design choices. Temperatures were fitted for single-view models and should be reassessed on separate four-view calibration data.

Each CNN averages logits for the full padded view, horizontal flip, 6% center crop per edge resized to the input size and its flip. On the separate 29-case audit, the gate rejected one Frogeye and 12 complex images. The full pipeline correctly classified three Frogeye photos, deferred eight, deferred 17 complex photos and issued one unsupported diagnosis. Complex cases are a limited proxy for unfamiliar inputs.

## Reproduction

Use the local project environment with the verified V2.4 GPU checkpoints, previous indexes, pinned CLIP cache, V2.4 field photos and original replay bundle. Run from repository root. The first two commands prepare image views. The TTA command resumes cached logits. Rebuild the cache if preprocessing changes.

~~~sh
python -m leafy.v2.views24
python -m leafy.v2.audit25
python -m leafy.v2.ood25
python -m leafy.v2.tta25
python -m leafy.v2.compare25
python -m leafy.v2.inference25 artifacts/live-check/p1.jpg
python -m unittest discover -s tests -v
~~~

[Gate settings](gate.json) · [Mapping audit](references.csv) · [Full results](metrics.json) · [Paired decisions](predictions.csv) · [Held-out reference audit](audit.csv)

The live app and workflows are unchanged. The CLI is a local research candidate. Offline replay reuses frozen CLIP vectors and saved historical decisions matched by image hash.
