# Leafy V2.7 field expansion

Research branch only. The live V2 app, existing splits, previous checkpoints, Actions workflows and V2.6 decision rules are unchanged.

## Frozen data

The [Plant Pathology 2021 collection](https://huggingface.co/datasets/timm/plant-pathology-2021) supplied single-label candidates from rows 12500 through 17599. See candidates.json for the sampled IDs and pinned revision, field.csv for accepted hashes and splits, and screen.json for exclusions. Seed 27 determines sampling. Every fifth retained example within a class goes to validation, starting with the first.

| Class | Screened | Excluded | Added train | Added validation | Total train |
|---|---:|---:|---:|---:|---:|
| Healthy | 300 | 0 | 240 | 60 | 841 |
| Rust | 434 | 342 | 73 | 19 | 325 |
| Scab | 300 | 74 | 180 | 46 | 616 |
| All additions | 1,034 | 416 | 493 | 125 | |

The V2.4 replay stays intact. Total training grew from 2,063 to 2,556 images and validation from 1,040 to 1,165. Earlier manifests, Cornell hashes, the 437 evaluation uploads, previous field additions and V2.4 negative examples served as exclusion references. Screening uses available SHA-256, pixel hashes and perceptual fingerprints with flips, rejecting distances of six or less. Photos may still share a tree, orchard or capture session. Rust remains underrepresented relative to healthy. No test images enter the replay.

## Reproduction

Use the project environment with Pillow 12.2.0 and the original V2.4 input ZIP in artifacts/v24. To restore the frozen addition and rebuild the training ZIP, run the following from the repository root.

~~~sh
python -m leafy.v2.restore27
~~~

For auditing the original sampling process, download27 and field27 require the earlier local screening references. They regenerate manifests. Use restore27 to reproduce the frozen selection.

Open [Leafy27.ipynb](Leafy27.ipynb) in Google Colab with a free T4. Use Files to upload artifacts/v27/leafy27.zip and run all cells. Expected SHA-256 is 8fa65f7a266fab5a20f51f1cf4a941db8de0069a63693de5d4e60b0467e040a0. The notebook starts from the same two released V2 parents as V2.4, trains the last stages and classifiers for five epochs, and saves the best mean of original and field validation macro-F1 including epoch zero. Download Leafy27-results.zip before ending the session.

~~~sh
python -m leafy.v2.verify27 --results PATH_TO_DOWNLOADED_ZIP
python -m leafy.v2.compare27
~~~

Import expects a fresh artifacts/v27/gpu directory. The comparison requires verified V2.4 logits and checks row alignment before comparing the same 812 original and 228 field validation images. The additional 125 images contribute to epoch selection. Field validation has no black rot examples. Validation metrics cannot establish independent upload accuracy. Rebuild retrieval and recalibrate trust, OOD and selective thresholds on training and validation data before evaluating the complete candidate against held-out images.

## Colab T4 run

The [Colab run](https://colab.research.google.com/drive/19hftTNpraPQwnPyPkiHOUnFIzwaWUNf7) selected epoch 5 for both models. Both used the same 353 field and 812 original validation rows. The figures below come from notebook output. The two common columns use the identical 228 field images, allowing a direct comparison.

| CNN | V2.4 common F1 | V2.7 common F1 | V2.7 expanded field F1 | V2.7 original F1 |
|---|---:|---:|---:|---:|
| ConvNeXt-Tiny | 0.8801 | 0.8696 | 0.8777 | 0.9674 |
| EfficientNet-B3 | 0.9134 | 0.9111 | 0.9150 | 0.9603 |

All F1 values are macro averages over classes present in each validation group. On the 125 newly added validation images, ConvNeXt-Tiny got 57/60 healthy, 19/19 rust and 44/46 scab correct. EfficientNet-B3 got 58/60, 19/19 and 43/46 respectively.

On the common field set, ConvNeXt-Tiny missed one more powdery mildew image than V2.4. EfficientNet-B3 got one more healthy and one fewer scab image correct. Neither improved common field macro-F1. Keep both as research candidates.

The result archive contains 143,720,386 bytes. The notebook reported the following SHA-256 values.

~~~text
e8cf33583560a8b2d339ed095fd7782c59539e4b99cc033582d531f6439bb264  Leafy27-results.zip
ad1b1ffbb5e278af6ceaceed5f7ac50f899fdf8e4ed06d706c2f846295f0aad0  convnext_tiny.pt
374e889a240ab44de3be144634d53091ecc9fb394403ece04dd23215fe15cb78  efficientnet_b3.pt
~~~

## Verified field replay

See the [437-image comparison](comparison.md) and [image-level decisions](predictions.csv). Both downloaded checkpoints verified. The comparison changes weights only and keeps the V2.6 controller fixed. Keep the candidate offline.

With verified V2.7 weights, the earlier local upload collection, V2.5 logits, CLIP cache, reference banks and V2.6 profile available, run the following. The HTML renderer uses Python Markdown.

~~~sh
python -m leafy.v2.replay27
python -m leafy.v2.report27
python -m leafy.v2.render27
~~~
