# Leafy V2.4 · Real-world comparison

**Keep V2 live.** V2.4 correctly answered 26 of 412 supported uploads, made two mistakes and sent 384 for review. It rejected all 25 unsupported mosaic cases. Across the whole collection that means 28 diagnoses and 409 deferrals. The 92.9% accuracy among issued answers is based on only 28 decisions.

**The main constraint is the out-of-distribution (OOD) gate.** It stopped 351 supported images before the confidence and agreement checks. Compared with the same pair running without this gate, it blocked 95 correct calls, 28 errors and 11 incorrect mosaic diagnoses. Removing the gate outright would bring back those errors.

**Compared with V2.3**, V2.4 deferred 45 of the previous 46 mistakes and repeated one. It also deferred 85 of the previous 103 correct answers. It answered eight previously deferred cases correctly and one incorrectly. On PlantDoc it answered just six of 267 photos.

**The two new diseases show the gap between recognition and delivery.** Each CNN recognized 59 of 60 Alternaria photos, yet only 11 reached the user as correct diagnoses. ConvNeXt recognized eight of ten mildew photos and EfficientNet recognized nine. Only three passed all checks. Healthy, rust and scab together received nine correct answers from 332 photos, including only one correct scab diagnosis.

**Next experiment.** Reconcile the black rot and frogeye labels, then use a new field calibration set with verified healthy leaves, rust, scab and unsupported diseases from different orchards. Compare policies at the same coverage and the same mosaic rejection target. Keep this replay out of fitting and reserve another collection for final testing.


## Decisions across all five versions

| Version | Correct | Wrong | Deferred | Coverage | Accuracy issued | Correct/input | 95% interval | Mosaic rejected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2 | 90 | 17 | 305 | 26.0% | 84.1% | 21.8% | 76.0%–89.8% | 24/25 |
| V2.1 | 66 | 13 | 333 | 19.2% | 83.5% | 16.0% | 73.9%–90.1% | 25/25 |
| V2.2 | 48 | 8 | 356 | 13.6% | 85.7% | 11.7% | 74.3%–92.6% | 25/25 |
| V2.3 | 103 | 46 | 263 | 36.2% | 69.1% | 25.0% | 61.3%–76.0% | 10/25 |
| V2.4 | 26 | 2 | 384 | 6.8% | 92.9% | 6.3% | 77.4%–98.0% | 25/25 |

Coverage counts images that received a diagnosis. Accuracy issued divides correct answers by all issued answers. Correct/input uses all 412 supported images, so it reflects the cost of deferring. The 95% Wilson intervals describe accuracy among issued answers only. Repeated sources and proxy labels limit interpretation. For unsupported mosaic the desired outcome is review. No mosaic image is included in the six-class accuracy calculations.

## Where the decisions changed

### Earlier uploads · 145 supported images

| Version | Correct | Wrong | Deferred | Coverage | Accuracy issued | Correct/input |
| --- | --- | --- | --- | --- | --- | --- |
| V2 | 37 | 3 | 105 | 27.6% | 92.5% | 25.5% |
| V2.1 | 47 | 3 | 95 | 34.5% | 94.0% | 32.4% |
| V2.2 | 37 | 2 | 106 | 26.9% | 94.9% | 25.5% |
| V2.3 | 77 | 3 | 65 | 55.2% | 96.2% | 53.1% |
| V2.4 | 21 | 1 | 123 | 15.2% | 95.5% | 14.5% |

### PlantDoc · 267 supported images

| Version | Correct | Wrong | Deferred | Coverage | Accuracy issued | Correct/input |
| --- | --- | --- | --- | --- | --- | --- |
| V2 | 53 | 14 | 200 | 25.1% | 79.1% | 19.9% |
| V2.1 | 19 | 10 | 238 | 10.9% | 65.5% | 7.1% |
| V2.2 | 11 | 6 | 250 | 6.4% | 64.7% | 4.1% |
| V2.3 | 26 | 43 | 198 | 25.8% | 37.7% | 9.7% |
| V2.4 | 5 | 1 | 261 | 2.2% | 83.3% | 1.9% |

### Paired outcomes on the same 412 photos

Read each pair from the older version to V2.4. C means correct, W means wrong and D means deferred. For example, W → D counts earlier mistakes now sent for review.

| Baseline | C → C | W → C | D → C | C → W | W → W | D → W | C → D | W → D | D → D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2 | 14 | 1 | 11 | 0 | 1 | 1 | 76 | 15 | 293 |
| V2.1 | 15 | 0 | 11 | 0 | 2 | 0 | 51 | 11 | 322 |
| V2.2 | 17 | 0 | 9 | 0 | 1 | 1 | 31 | 7 | 346 |
| V2.3 | 18 | 0 | 8 | 0 | 1 | 1 | 85 | 45 | 254 |

## Results by true class

Each cell lists **correct / wrong / deferred**. Black rot and mildew have only ten cases each.

| Class | Images | V2 | V2.1 | V2.2 | V2.3 | V2.4 |
| --- | --- | --- | --- | --- | --- | --- |
| Healthy | 144 | 24 / 4 / 116 | 5 / 2 / 137 | 6 / 1 / 137 | 3 / 9 / 132 | 5 / 1 / 138 |
| Black rot | 10 | 5 / 0 / 5 | 9 / 0 / 1 | 9 / 0 / 1 | 9 / 0 / 1 | 3 / 0 / 7 |
| Rust | 91 | 23 / 4 / 64 | 13 / 6 / 72 | 9 / 3 / 79 | 20 / 19 / 52 | 3 / 0 / 88 |
| Scab | 97 | 16 / 7 / 74 | 9 / 4 / 84 | 4 / 3 / 90 | 11 / 18 / 68 | 1 / 1 / 95 |
| Powdery mildew | 10 | 4 / 0 / 6 | 1 / 0 / 9 | 2 / 0 / 8 | 9 / 0 / 1 | 3 / 0 / 7 |
| Alternaria | 60 | 18 / 2 / 40 | 29 / 1 / 30 | 18 / 1 / 41 | 51 / 0 / 9 | 11 / 0 / 49 |

### V2.4 error analysis

| True class | Correct | Wrong | Deferred | Coverage | Accuracy issued | Correct/input |
| --- | --- | --- | --- | --- | --- | --- |
| Healthy | 5 | 1 | 138 | 4.2% | 83.3% | 3.5% |
| Black rot | 3 | 0 | 7 | 30.0% | 100.0% | 30.0% |
| Rust | 3 | 0 | 88 | 3.3% | 100.0% | 3.3% |
| Scab | 1 | 1 | 95 | 2.1% | 50.0% | 1.0% |
| Powdery mildew | 3 | 0 | 7 | 30.0% | 100.0% | 30.0% |
| Alternaria | 11 | 0 | 49 | 18.3% | 100.0% | 18.3% |

| File | Dataset | Reference | Issued | ConvNeXt confidence | EfficientNet confidence |
| --- | --- | --- | --- | --- | --- |
| f109.jpg | prior170 | Healthy | Alternaria | 97.31% | 93.64% |
| g034.jpg | PlantDoc | Scab | Rust | 97.84% | 91.50% |

## What the individual CNNs recognized

Both CNNs ran on every photo for diagnosis of failures, including images that the V2.4 decision rule would stop at the gate. These are forced predictions with no deferral. The counts below are correct predictions by true class. The earlier CNNs used four views and V2.4 uses one, so the comparison also reflects preprocessing.

| Model | Healthy | Black rot | Rust | Scab | Powdery mildew | Alternaria | Correct | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2 ConvNeXt | 43 | 10 | 34 | 45 | 5 | 58 | 195/412 | 47.3% | 54.6% |
| V2 EfficientNet | 60 | 10 | 36 | 31 | 4 | 53 | 194/412 | 47.1% | 47.2% |
| V2.2 ConvNeXt | 89 | 10 | 42 | 30 | 9 | 56 | 236/412 | 57.3% | 59.7% |
| V2.2 EfficientNet | 92 | 10 | 30 | 20 | 9 | 55 | 216/412 | 52.4% | 51.7% |
| V2.4 ConvNeXt | 79 | 10 | 40 | 26 | 8 | 59 | 222/412 | 53.9% | 61.6% |
| V2.4 EfficientNet | 85 | 10 | 42 | 30 | 9 | 59 | 235/412 | 57.0% | 55.5% |

### V2.4 forced predictions by true class

#### ConvNeXt-Tiny

| Reference ↓ / prediction → | Healthy | Black rot | Rust | Scab | Powdery mildew | Alternaria |
| --- | --- | --- | --- | --- | --- | --- |
| Healthy | 79 | 0 | 9 | 0 | 0 | 56 |
| Black rot | 0 | 10 | 0 | 0 | 0 | 0 |
| Rust | 4 | 0 | 40 | 2 | 2 | 43 |
| Scab | 2 | 1 | 22 | 26 | 2 | 44 |
| Powdery mildew | 1 | 0 | 0 | 0 | 8 | 1 |
| Alternaria | 0 | 0 | 0 | 0 | 1 | 59 |

#### EfficientNet-B3

| Reference ↓ / prediction → | Healthy | Black rot | Rust | Scab | Powdery mildew | Alternaria |
| --- | --- | --- | --- | --- | --- | --- |
| Healthy | 85 | 7 | 6 | 0 | 1 | 45 |
| Black rot | 0 | 10 | 0 | 0 | 0 | 0 |
| Rust | 2 | 3 | 42 | 6 | 5 | 33 |
| Scab | 7 | 5 | 20 | 30 | 8 | 27 |
| Powdery mildew | 0 | 0 | 0 | 0 | 9 | 1 |
| Alternaria | 0 | 0 | 0 | 1 | 0 | 59 |

## Deferral audit

The frozen gate checks CLIP similarity and the margin over a separate negative reference bank. The remaining photos must have matching CNN labels with both temperature-scaled confidences at least 90%. Each image appears once under its first stopping point.

| Slice | Outside reference | Disagreement | Low confidence | Issued |
| --- | --- | --- | --- | --- |
| Earlier supported | 107 | 7 | 9 | 22 |
| PlantDoc | 244 | 10 | 7 | 6 |
| All supported | 351 | 17 | 16 | 28 |
| Mosaic | 25 | 0 | 0 | 0 |

### Effect of the gate with the same CNNs and confidence rule

| Version | Correct | Wrong | Deferred | Coverage | Accuracy issued | Correct/input | Mosaic rejected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gate bypassed | 121 | 30 | 261 | 36.7% | 80.1% | 29.4% | 14 |
| Frozen gate | 26 | 2 | 384 | 6.8% | 92.9% | 6.3% | 25 |

The bypass is a diagnostic counterfactual. The production app was unchanged. The replay was never used to adjust thresholds during this run.

## Verification and limits

The downloaded ZIP contained both checkpoints, histories, validation logits and the exact training manifest. The model names, six-label order, parent hashes, archive hash, selected epochs, validation IDs, targets and recorded Colab histories matched. Validation macro-F1 was recomputed from all 1,040 saved outputs per model. Three validation images per checkpoint were recomputed locally and agreed within absolute and relative tolerances of 0.001.

| Checkpoint | Epoch | Field macro-F1 | Original macro-F1 | Temperature |
| --- | --- | --- | --- | --- |
| convnext_tiny | 4 | 88.0% | 96.7% | 0.9015 |
| efficientnet_b3 | 5 | 91.3% | 96.0% | 0.8548 |

The 228 field validation photos exclude black rot. The original validation set includes 812 photos. Both sets informed checkpoint selection. The 437-image replay is also a previously examined collection. Its results cannot establish performance on independent orchards. PlantDoc’s 89 generic apple-leaf labels are healthy proxies and may include fruit or mixed scenes. Some Alternaria photos may share capture sessions with the field extension.

The project’s original label mapping treats Frogeye leaf spot as black rot. The negative bank contains 42 images labeled frog_eye_leaf_spot. Review this overlap before interpreting rejection as detection of a novel disease. The 25 mosaic cases measure rejection of one unsupported condition only.

Each replay image matched its original SHA-256. V2 through V2.3 use saved decisions joined by image hash. V2.4 uses the verified weights and cached CLIP embeddings for those same files, with the frozen 6,334 known and 114 negative references. Lossless padded inputs were prepared separately for memory efficiency. The replay is local and does not measure live Streamlit upload behavior.
