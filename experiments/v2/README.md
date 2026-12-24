# Leafy V2 | Expanded training and CNN fine-tuning

V2 is an isolated experiment. The public Streamlit app, V1 retrieval index, calibrated trust profiles, prediction cache, results and scheduled GitHub Actions still use V1. Training uses no cloud inference keys.

## Pilot results

Both models selected epoch four by validation macro-F1. Neither improved overall accuracy on the 90 original test photos. Keep V1 deployed. These are individual CNN comparisons at full coverage. V1's selective app accuracy excludes deferred photos and uses a different denominator.

| Model | V1 test | V2 validation | V2 test | V2 test macro-F1 | Fixed / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ResNet-18](resnet18/test.json) | 75/90 (83.33%) | 79/90 (87.78%) | 73/90 (81.11%) | 80.91% | 7 / 9 |
| [EfficientNet-B0](efficientnet_b0/test.json) | 74/90 (82.22%) | 74/90 (82.22%) | 71/90 (78.89%) | 78.99% | 6 / 9 |

[Paired counts](paired.csv) compare each image against its V1 prediction. ResNet improved from 12 to 13 correct on powdery mildew and from 11 to 13 on Alternaria, but dropped from 14 to 10 on black rot and from 12 to 9 on scab. EfficientNet dropped from 11 to 9 on scab. Each class has only 15 test images. The pilot changes the training set, preprocessing and learning method together, so it cannot isolate which change drove each difference. Neither V2 model has been evaluated on independent uploads or scored on Cornell.

Training histories for [ResNet](resnet18/history.csv) and [EfficientNet](efficientnet_b0/history.csv) record all five epochs. Confusion matrices use healthy, black rot, rust, scab, powdery mildew and Alternaria leaf spot in that order. Rows are true classes.

## Cohort

The [manifest](manifest.csv) starts with all 598 rows from the [original split](../../results/data/processed/manifest.csv). Seed 42 reproduces the 600 source selections from [AppleLeaf9](https://github.com/JasonYangCode/AppleLeaf9/tree/0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2), including the two V1 exclusions. The sampler blocks those source blobs and selects up to 250 more per class from the same revision. The Git blob ID checks every download. See [dataset attribution](../../README.md#dataset-attribution).

| Class | V1 train | Added | V2 train |
| --- | ---: | ---: | ---: |
| Healthy | 70 | 0 | 70 |
| Black rot | 70 | 250 | 320 |
| Rust | 68 | 142 | 210 |
| Scab | 70 | 226 | 296 |
| Powdery mildew | 70 | 250 | 320 |
| Alternaria leaf spot | 70 | 246 | 316 |
| Total | 418 | 1,114 | 1,532 |

The 90 validation and 90 test photos stay fixed at 15 per class. Of 1,500 additional candidates, screening excluded 6 matches to V1, 377 to Cornell and 3 duplicates among additions. See [exclusion reasons](excluded.json). All 250 healthy candidates were excluded, including 248 Cornell matches. Class weighting cannot replace more independent healthy data.

New photos are screened by 64-bit difference hash at Hamming distance up to four, including horizontal and vertical reflections and their combination. The [Cornell exclusion list](cornell-dhash.json) contains only the original-orientation hash of each of the 1,821 pinned field photos, in source order. It was computed as the first difference hash from each image via [the Cornell reader](../../leafy/cornell.py), after verifying the parquet SHA-256. No field labels enter training. Candidate variants are compared with these hashes. This screen can miss related photos and reject unrelated ones. V1 rows remain unchanged, so source independence is still unproven.

## Training protocol

Both classifiers start from ImageNet weights. ResNet-18 updates layer4 and the new six-way head. EfficientNet-B0 updates the final two feature modules and a new head. Other parameters and frozen batch normalization statistics stay fixed. The input preserves the whole leaf by padding to 160 x 160. Horizontal flips, rotations up to 15 degrees and color jitter apply only during training.

The CPU pilot uses five epochs, batches of 32, inverse-frequency weighted cross-entropy and AdamW. Stage and head learning rates start at 0.0001 and 0.001. Validation macro-F1 selects the best checkpoint. Learning rates decrease on a plateau and early stopping uses three epochs without improvement. Training loss uses weighted batch means. Validation and test loss use ordinary cross-entropy. Training and validation accuracy use different image transforms.

## Reproduce from the repository root

Use Python 3.13 and a separate environment if installing dependencies. Existing runs are protected against accidental overwrite. Weights live under the ignored artifacts/v2 directory grouped by manifest digest and model. Use a fresh working copy to repeat training from scratch.

```powershell
python -m pip install -r experiments/v2/requirements.txt
python -m leafy.v2.data --extra 250
python -m leafy.v2.train --model resnet18 --epochs 5
python -m leafy.v2.train --model efficientnet_b0 --epochs 5
python -m leafy.v2.train --model resnet18 --evaluate
python -m leafy.v2.train --model efficientnet_b0 --evaluate
python -m leafy.v2.compare
```

To try a private photo locally after training, run the following command with the original training manifest and checkpoint present.

```powershell
python -m leafy.v2.train --model resnet18 --predict "C:\photos\leaf.jpg"
```

The command returns one CNN label and six uncalibrated scores. It has no unknown class or automatic human referral. A high score on an unfamiliar image may be wrong.

## Next evaluation

Collect independently labeled phone photos, including healthy leaves and scab under varied lighting. Freeze this new holdout before tuning. Compare V1 and V2 on the same field examples and inspect false healthy predictions. Rebuild training-only retrieval and recalibrate validation trust and deferrals before considering a deployment change. The original test set has been inspected repeatedly, so these pilot scores are exploratory.
