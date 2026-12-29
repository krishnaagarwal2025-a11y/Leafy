# Leafy V2.7 | 437-image regression report

**Keep V2 live.** V2.7 correctly diagnosed 67 of 412 supported uploads, eight more than V2.6 but 23 fewer than V2. Among the 71 diagnoses issued, 67 were correct (94.4%). This excludes 341 deferrals. Live V2 figures come from the saved replay, not new web requests.

## What changed

- Both CNNs improved by about 4.6 percentage points in forced classification accuracy. ConvNeXt-Tiny recognized 14 more healthy leaves. EfficientNet-B3 recognized ten more healthy leaves and ten more rust cases.
- V2.7 answered 16 cases previously deferred by V2.6, getting 13 right. It deferred five prior correct calls and five prior errors. The remaining prior error persisted. None of the six prior errors became a correct diagnosis.
- Scab accounted for all four supported mistakes. Three were labeled rust and one Alternaria. Only five of 97 scab cases were correctly diagnosed. Both unsupported mosaic mistakes also received Alternaria labels.
- Removing disagreement review would leave 65 correct and three wrong. The review added two correct diagnoses and one error. Low confidence and the OOD gate together account for 270 of 341 supported deferrals.
- On the earlier 228 field validation images, macro-F1 fell from 0.880 to 0.870 for ConvNeXt-Tiny and from 0.913 to 0.911 for EfficientNet-B3. The replay gains vary by dataset. Prioritize field scab examples, validation-only recalibration and comparison at equal coverage before promotion.

## Verification and method

Both epoch-five checkpoints passed archive and weight hash checks, strict loading, validation ID and label checks, validation score reproduction and three sampled CPU logit checks per model.

Four views per image. The comparison swaps the CNN weights only. It freezes the V2.6 temperatures, class thresholds, trust, seven-neighbor evidence, OOD gate and disagreement review. V2.6 labels and reasons were reproduced on all 437 hashes before scoring. No upload labels were used for fitting.

## Supported cases

Coverage counts issued diagnoses out of 412. Accuracy uses only issued diagnoses. Yield counts correct diagnoses out of 412. Mosaic deferrals are desirable and excluded from these denominators.

| Version | Correct | Wrong | Deferred | Coverage | Accuracy | Yield | Mosaic deferred |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2.0 | 90 | 17 | 305 | 26.0% | 84.1% | 21.8% | 24/25 |
| V2.1 | 66 | 13 | 333 | 19.2% | 83.5% | 16.0% | 25/25 |
| V2.2 | 48 | 8 | 356 | 13.6% | 85.7% | 11.7% | 25/25 |
| V2.3 | 103 | 46 | 263 | 36.2% | 69.1% | 25.0% | 10/25 |
| V2.4 | 26 | 2 | 384 | 6.8% | 92.9% | 6.3% | 25/25 |
| V2.5 | 67 | 8 | 337 | 18.2% | 89.3% | 16.3% | 23/25 |
| V2.6 | 59 | 6 | 347 | 15.8% | 90.8% | 14.3% | 24/25 |
| V2.7 | 67 | 4 | 341 | 17.2% | 94.4% | 16.3% | 23/25 |

## Individual CNNs before deferral

Forced six-class predictions on all 412 supported images. Each class column gives correct predictions over its reference count.

| Weights | Accuracy | Macro-F1 | Healthy | Black rot | Rust | Scab | Mildew | Alternaria |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v26_convnext_tiny | 53.4% | 0.624 | 81/144 | 10/10 | 36/91 | 25/97 | 9/10 | 59/60 |
| v26_efficientnet_b3 | 57.0% | 0.548 | 93/144 | 10/10 | 39/91 | 25/97 | 9/10 | 59/60 |
| v27_convnext_tiny | 58.0% | 0.648 | 95/144 | 10/10 | 38/91 | 27/97 | 9/10 | 60/60 |
| v27_efficientnet_b3 | 61.7% | 0.618 | 103/144 | 10/10 | 49/91 | 24/97 | 9/10 | 59/60 |

## Correct / wrong / deferred

| Reference | Count | V2 | V2.6 | V2.7 |
|---|---:|---:|---:|---:|
| supported | 412 | 90 / 17 / 305 | 59 / 6 / 347 | 67 / 4 / 341 |
| mosaic | 25 | 0 / 1 / 24 | 0 / 1 / 24 | 0 / 2 / 23 |
| prior170 | 145 | 37 / 3 / 105 | 44 / 0 / 101 | 46 / 1 / 98 |
| PlantDoc | 267 | 53 / 14 / 200 | 15 / 6 / 246 | 21 / 3 / 243 |
| healthy | 144 | 24 / 4 / 116 | 16 / 0 / 128 | 19 / 0 / 125 |
| black_rot | 10 | 5 / 0 / 5 | 4 / 0 / 6 | 4 / 0 / 6 |
| rust | 91 | 23 / 4 / 64 | 9 / 2 / 80 | 12 / 0 / 79 |
| scab | 97 | 16 / 7 / 74 | 5 / 4 / 88 | 5 / 4 / 88 |
| powdery_mildew | 10 | 4 / 0 / 6 | 4 / 0 / 6 | 5 / 0 / 5 |
| alternaria_leaf_spot | 60 | 18 / 2 / 40 | 21 / 0 / 39 | 22 / 0 / 38 |

## Paired changes on supported images

| V2.6 to V2.7 | Correct | Wrong | Deferred |
|---|---:|---:|---:|
| correct | 54 | 0 | 5 |
| wrong | 0 | 1 | 5 |
| defer | 13 | 3 | 331 |

## V2.7 decisions

| Reason | Supported | Mosaic |
|---|---:|---:|
| agreement | 68 | 2 |
| evidence_supported | 3 | 0 |
| low_confidence | 155 | 18 |
| outside_reference_distribution | 115 | 3 |
| strong_opposition | 2 | 0 |
| uncertain_domain | 40 | 1 |
| unconfirmed_alternaria | 10 | 0 |
| weak_evidence | 13 | 1 |
| weak_proposer | 6 | 0 |

### Incorrect calls including unsupported images

| File | Reference | V2.6 | V2.7 | Reason |
|---|---|---|---|---|
| p3.jpg | scab | defer | rust | agreement |
| f204.jpg | apple_mosaic | alternaria_leaf_spot | alternaria_leaf_spot | agreement |
| f208.jpg | apple_mosaic | defer | alternaria_leaf_spot | agreement |
| g034.jpg | scab | defer | rust | agreement |
| g084.jpg | scab | defer | rust | evidence_supported |
| g107.jpg | scab | alternaria_leaf_spot | alternaria_leaf_spot | agreement |

These uploads have informed earlier design choices. PlantDoc generic leaf labels are healthy proxies. Black rot and powdery mildew have only ten images each. Use a fresh orchard holdout before deployment. The frozen V2.6 calibration may transfer poorly to new weights. Refit on validation only before testing a revised controller.

See [predictions](predictions.csv), [metrics](metrics.json), [checkpoint verification](gpu_results.json) and [common validation](common_validation.json).
