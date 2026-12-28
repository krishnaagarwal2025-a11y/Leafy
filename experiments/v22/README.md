# Leafy V2.2 field fine-tuning

The first Colab Tesla T4 run completed five epochs per backbone. Epoch zero is the released V2 checkpoint evaluated with the same resized JPEG inputs and single-view preprocessing. The model selection score is the equal-weight mean of original six-class validation macro-F1 and the two-class field validation macro-F1. Both models predict six classes throughout.

| Model | Selected epoch | Field before | Field after | Original before | Original after |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 4 | 0.2508 | 0.9089 | 0.9780 | 0.9688 |
| EfficientNet-B3 | 5 | 0.3594 | 0.9500 | 0.9822 | 0.9661 |

These are validation results for model selection. They do not measure live app accuracy. The new healthy images come from [Plant Pathology 2021](https://huggingface.co/datasets/timm/plant-pathology-2021) and mildew from [ICAR-CITH](https://data.mendeley.com/datasets/gm6mfz8fz6/1). Source and class coincide in the field subset. Source recognition could explain some of the gains. The previous 170 regression images were excluded by exact and perceptual screening, but some come from the same collections. Do not claim orchard independence.

## Data and training

The 432 new images include 243 healthy and 102 powdery mildew training images plus 61 healthy and 26 mildew validation images. Only single-label rows from the 2021 collection were considered. All 305 candidate mildew images from that collection failed duplicate screening. CITH selection used different filename time windows from the prior regression images. May 2 CITH candidates are validation only. Every fifth retained healthy image in the seeded ordering goes to validation. Exclusions include exact hashes and difference hash distances of six bits or less with flips. See field.csv for source row or filename and hash.

The released weights already learned from the original training set. This run adds 190 original training photos per class to the new training set for 1,485 training examples. All original 812 validation photos remain in validation for a total of 899. The original splits are unchanged. The compact archive uses 384-pixel maximum edge JPEGs stripped of EXIF. No test split is used to tune.

Run from the repo root with the V2 environment. Use the frozen manifests rather than resampling.

    python -m leafy.v2.restore22
    python -m leafy.v2.notebook22
    python -m unittest discover -s tests -v

Upload Leafy22.ipynb to Colab and supply artifacts/v22/leafy22.zip when prompted. The notebook checks the archive and parent hashes, fine-tunes the last feature blocks and classifier and exports weights, temperatures, validation logits and epoch histories. Preserve the ZIP outside Colab before releasing its temporary runtime. The temperature is fitted on validation logits. Refer to tune22.py for V2.2 settings because config also inherits historical V2 fields.

Before deployment, evaluate on additional independently sourced photos with both classes represented at each site. Check the other four classes, refresh retrieval and recalibrate trust, OOD and selective decisions using validation only. Production stays on V2.

## Checkpoint provenance

The T4 runtime expired without a verified local export. The numbers in colab_epochs.csv were transcribed from the saved notebook output. The local checkpoint archive is a separate full-precision CPU rerun of the same experiment, not the original T4 weights. The data hashes, initial checkpoints, validation cohort, selection rule and number of epochs are the same. Hardware, precision and random augmentation streams can differ.

To run locally from a verified archive on a clean workspace and package the resulting pair, run these commands in order.

    python -m leafy.v2.local22
    python -m leafy.v2.verify22

The verifier checks the model architecture, data and parent digests, selection epoch, all validation IDs and labels, recomputed macro-F1 from saved logits and three forward-pass comparisons per model. Output files live under artifacts/v22/cpu and artifacts/v22/Leafy22-local.zip. Raw photos and checkpoints are excluded from Git.

## Verified local candidates

Both full-precision models selected epoch 5. The local archive passed CRC, strict weight loading, sampled forward replay and metric checks. See cpu_results.json for checksums and all epochs.

| Model | New healthy | New mildew | Field macro-F1 | Six-class macro-F1 |
|---|---:|---:|---:|---:|
| ConvNeXt-Tiny | 59/61 | 19/26 | 0.9047 | 0.9700 |
| EfficientNet-B3 | 61/61 | 22/26 | 0.9583 | 0.9583 |
