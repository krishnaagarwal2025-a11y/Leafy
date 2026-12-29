# Leafy V2.8 | Retrieval and selective review

**Keep V2 deployed.** This offline candidate produced one fewer incorrect supported diagnosis than V2.7 and the same number of correct diagnoses. Its 95.7% accuracy among answers covers only 70 of 412 supported photos. The current evidence does not demonstrate better coverage or generalization.

## Matched replay

The same four-view V2.7 CNN logits were used for all candidate rows. Classifier training was unchanged. V2 figures are saved baseline decisions. Mosaic deferrals are desirable and excluded from coverage and accuracy.

| Pipeline | Correct | Wrong | Deferred | Coverage | Accuracy among answers | Mosaic deferred |
|---|---:|---:|---:|---:|---:|---:|
| Live V2 baseline | 90 | 17 | 305 | 26.0% | 84.1% | 24/25 |
| V2.7 | 67 | 4 | 341 | 17.2% | 94.4% | 23/25 |
| New banks and calibration with previous review | 56 | 4 | 352 | 14.6% | 93.3% | 24/25 |
| New banks and calibration without review | 55 | 3 | 354 | 14.1% | 94.8% | 24/25 |
| Full V2.8 | 67 | 3 | 342 | 17.0% | 95.7% | 24/25 |

| Reference | Count | V2.7 correct / wrong | V2.8 correct / wrong |
|---|---:|---:|---:|
| Healthy | 144 | 19 / 0 | 18 / 0 |
| Black rot | 10 | 4 / 0 | 2 / 0 |
| Rust | 91 | 12 / 0 | 13 / 0 |
| Scab | 97 | 5 / 4 | 6 / 3 |
| Powdery mildew | 10 | 5 / 0 | 7 / 0 |
| Alternaria | 60 | 22 / 0 | 21 / 0 |

The 267 PlantDoc cases received 22 correct and three incorrect diagnoses. Generic leaf labels are healthy proxies. The earlier 145 supported cases received 45 correct and zero incorrect diagnoses. The collection informed earlier design choices and the rust safeguard. It is a regression set. No external logits or labels entered calibration.

## Method

- Rebuilt exact FAISS inner-product indexes from normalized CLIP ViT-B/32 embeddings. The positive bank combines 5,411 release rows with the field training additions, including 493 new V2.7 examples and 42 Frogeye examples mapped to black rot. It contains 6,869 distinct keys. The separate bank contains 72 complex examples. Calibration and audit images are excluded. The memory-mapped vision encoder checks the local checkpoint hash and compares sample vectors against the prior cache.
- Recomputed four-view validation logits for 812 original and 353 field images. Fit each CNN temperature by negative log likelihood and each predicted-class trust by Laplace-smoothed precision. Agreement uses the lower confidence, a class-specific validation threshold and a 98% floor for caution. The [profile](profile.json) records all fitted values.
- The OOD gate uses the mean of the original and field fifth percentiles for nearest known cosine and the difference between top-three mean known and complex similarities. The severe floor is the lower first percentile. Reject below that severe floor, on negative margin or when both fifth-percentile checks fail. One failed check triggers caution. On the supported replay, hard rejections increased from 115 to 133. On a separate audit, 11/18 complex examples were rejected and seven flagged for caution. None of 11 Frogeye examples were rejected.
- Strong evidence requires at least five of seven neighbors and 70% weighted support. Contradictory evidence can veto agreements. A relaxed confidence floor requires at least 20 strongly supported normal validation agreements with zero observed errors. Alternaria cannot use a relaxed floor. Caution recovery retains the class cutoff and a 90% minimum.
- For normal disagreements, rank all six classes with 65% trust-weighted CNN probability and 35% neighbor support. Only a CNN proposal may win. Require a 0.20 lead, four votes, 55% support, a proposer meeting both 85% and its class cutoff and an opposing confidence below 90%. Rust and Alternaria require strong evidence. Third-class winners cause deferral.
- Five-fold validation cross-fitting refits OOD, trust, temperature and confidence rules within each fold. Review changed 995 correct, seven wrong and 163 deferred to 1,019 correct, eight wrong and 138 deferred. The CNN checkpoints were selected on this validation set, so these are controller diagnostics.

## Reproduction

Run from the project root in the project environment. Requires the verified V2.7 weights, original and field photos, pinned local CLIP checkpoint, release assets, prior V2.5 CLIP cache, V2.7 four-view replay cache and the original 437 uploads. Run sequentially on low-memory machines. FAISS binaries and logits stay under artifacts. Rebuild the profile whenever indexes or weights change.

~~~sh
python -m leafy.v2.features28
python -m leafy.v2.clip28
python -m leafy.v2.index28
python -m leafy.v2.calibrate28
python -m leafy.v2.compare28
python -m leafy.v2.inference28 artifacts/live-check/p1.jpg
python -m unittest discover -s tests -v
~~~

See [image decisions](predictions.csv), [metrics and ablations](metrics.json), [out-of-fold decisions](validation_oof.csv) and [reference labels](references.csv). Next evaluate OOD rejection on independent orchard and unsupported examples at matched coverage, with particular attention to scab and black rot.
