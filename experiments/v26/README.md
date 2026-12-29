# Leafy V2.6 · Confidence and disagreement review

**Research candidate only. Keep V2 deployed.** The stricter Alternaria rule reduced false calls from nine to five across 437 previously examined uploads. True Alternaria calls fell from 37 to 21, so precision for that label barely changed (80.4% to 80.8%). The rule mostly reduced how often the label was issued. The separate disagreement review recovered six correct diagnoses at the cost of one error.

## Matched replay

| Policy | Correct | Wrong | Deferred | Coverage | Accuracy among answers |
|---|---:|---:|---:|---:|---:|
| V2.5 | 67 | 8 | 337 | 18.2% | 89.3% |
| V2.6 without disagreement review | 53 | 5 | 354 | 14.1% | 91.4% |
| V2.6 complete | 59 | 6 | 347 | 15.8% | 90.8% |

The table covers the 412 supported images. The additional 25 mosaic cases should be deferred. V2.6 deferred 24 and labeled one Alternaria, compared with 23 deferrals in V2.5. The apparent improvement in accuracy among answers is small and uses different subsets. V2.6 delivers eight fewer correct answers overall on the supported collection.

| Reference | V2.5 correct / wrong / deferred | V2.6 correct / wrong / deferred |
|---|---:|---:|
| Healthy | 10 / 1 / 133 | 16 / 0 / 128 |
| Black rot | 4 / 0 / 6 | 4 / 0 / 6 |
| Rust | 9 / 3 / 79 | 9 / 2 / 80 |
| Scab | 3 / 4 / 90 | 5 / 4 / 88 |
| Powdery mildew | 4 / 0 / 6 | 4 / 0 / 6 |
| Alternaria | 37 / 0 / 23 | 21 / 0 / 39 |

Of 91 supported disagreements after OOD screening, 50 had domain warnings, 23 lacked neighbor support or score separation and 11 had insufficient proposer confidence. Seven received answers. Five healthy leaves and one scab leaf were correct. Both networks missed the true class for g042.jpg, where the review selected rust over healthy on a scab photo. The earlier supported cohort received 44 correct and zero wrong answers. PlantDoc received 15 correct and six wrong. Its generic leaf labels are healthy proxies. On a separate 29-case audit, V2.6 recognized six of 11 Frogeye cases as black rot and deferred five. It deferred 17 of 18 complex cases.

## Implementation and calibration

- Kept the V2.4 weights, four views, V2.5 label correction and OOD gate. Recomputed four-view validation logits for 812 original and 228 field photos. Fitted temperatures by negative log likelihood and estimated each model's predicted-class precision with Laplace smoothing.
- For agreement, use the lower calibrated confidence. For each predicted class start at the fifth percentile of correct agreements, bounded to 75–90%. For Alternaria start at 97%. Search upwards for at least 20 accepted examples with at most 2% observed error, zero for Alternaria. Insufficient evidence disables acceptance. Caution requires at least 98%. These are design targets on validation data, not field guarantees.
- Fitted thresholds are healthy 87%, black rot 83.72%, rust 90%, scab 75.52%, powdery mildew 75.26% and Alternaria 97%. Alternaria agreements also require two of seven training neighbors and at least 25% similarity-weighted support. Neighbor weights use softmax over cosine similarity with temperature 0.04.
- Re-evaluation uses the full two-classifier probability vectors and seven distinct labeled training neighbors. Score only the two proposed labels using 65% trust-weighted CNN probability and 35% retrieval support. Require a normal domain assessment, a score lead of 0.20, 55% support and at least four votes (five for Alternaria). The proposing CNN must meet both the class floor and 85%. Defer if the opposing CNN reaches 90%. No external API calls or additional CNN training are involved.
- Five-fold cross-fitting of temperatures, class thresholds and trust gave 894 correct, six wrong and 140 deferred among 1,040 validation images. The unchanged OOD gate and CNN selection already used these images. This is a controller diagnostic. The 437-image regression collection motivated the Alternaria safeguards and was excluded from threshold fitting. Use a new orchard-level holdout before deployment.

## Run locally

Requires the original validation files, verified V2.4 weights, V2.5 indexes, training metadata, local CLIP cache and saved V2.5 replay logits. From the repository root, use the project environment. The optional --limit 180 on features26 processes a bounded group per invocation. Repeat until both models have 1,040 cached records. Clear derived caches if preprocessing changes.

~~~sh
python -m leafy.v2.features26
python -m leafy.v2.calibrate26
python -m leafy.v2.compare26
python -m leafy.v2.inference26 artifacts/live-check/p12.jpg
python -m unittest discover -s tests -v
~~~

[Calibration profile](profile.json) · [Cross-fitted validation](validation_oof.csv) · [Replay metrics](metrics.json) · [Per-image evidence](predictions.csv) · [Separate audit](audit.csv)
