# Leafy V2.4 research checkpoint

The [Colab T4 run](https://colab.research.google.com/drive/1tboXKS61PTxY5hQjzZElU3erUN5shDkN) completed five epochs per model. The notebook verified the training ZIP and both V2 parents. See colab_history.json for the observed validation macro-F1 at each epoch. Epoch zero uses the original checkpoint. Selection maximizes the mean of both validation scores.

| Model | Selected epoch | Field before | Field after | Original before | Original after |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 4 | 0.5184 | 0.8801 | 0.9780 | 0.9674 |
| EfficientNet-B3 | 5 | 0.6122 | 0.9134 | 0.9822 | 0.9603 |

The 228 field validation images cover five classes, excluding black rot. The original 812 validation images cover six. These scores are for checkpoint selection only. Independent evaluation with the OOD gate remains pending. V2 stays deployed. The ZIP generated in temporary Colab storage is 143,679,029 bytes. Both downloaded checkpoints were imported and verified. See [replay report](comparison.md), [image-level decisions](replay_predictions.csv) and [validation verification](gpu_results.json). V2.4 remains an offline candidate.

## Expanded training data

[Plant Pathology 2021](https://huggingface.co/datasets/timm/plant-pathology-2021) single-label images, frozen IDs and revisions in field.csv. Screening used the V2.3 procedure plus the V2.3 additions, with earlier test images used only to exclude matches. Hash screening cannot guarantee different orchards or sessions.

| Class | Candidates | Excluded | New train | New validation |
|---|---:|---:|---:|---:|
| Healthy | 210 | 0 | 168 | 42 |
| Rust | 210 | 157 | 42 | 11 |
| Scab | 210 | 52 | 126 | 32 |

The replay includes the original 1,140-image training sample, all V2.2 and V2.3 additions and the new rows. Total 2,063 train and 1,040 validation. The notebook starts from the released V2 weights for reproducibility. Both models train their last stages and classifiers for five epochs with a baseline at epoch zero. Selection averages field and original validation macro-F1. The training archive contains no OOD examples.

## OOD gate in isolation

The positive FAISS bank contains 6,334 training images. A separate bank contains 114 complex and frog-eye examples. Reject if either the nearest known cosine or the difference between mean top-three known and negative cosine falls below its fifth percentile on known validation images. The joint gate rejected 104/1,040 calibration images and 27/29 held-out negative images (18/18 complex and 9/11 frog-eye). Negative examples share the collection source. Complex is a proxy for unsupported presentations.

On the previous 437 uploads the gate rejected all 25 mosaic images but also 351/412 supported images. Applied as a filter over frozen V2.3 decisions it would suppress 44 wrong and 83 correct supported answers. This is excessive rejection. These figures measure the gate alone. Future work should use a separate diverse calibration cohort to evaluate coverage before adoption. Keep the replay out of tuning. The optional single-view inference script requires model agreement and a provisional 90% confidence floor, still unvalidated.

## Reproduction

Use the existing V2.3 index and V2.2 replay archive. Run from repository root in the project environment. Restore frozen images instead of resampling the source pool. The download and screening scripts are for data provenance only.

~~~sh
python -m leafy.v2.restore24
python -m leafy.v2.pack24
python -m leafy.v2.verify24 --smoke
python -m leafy.v2.ood24
python -m leafy.v2.replay24
python -m unittest discover -s tests -v
~~~

Replay requires the previous local 437-image regression CSV and cached CLIP vectors. Open Leafy24.ipynb in a free Colab T4 session, run all and upload artifacts/v24/leafy24.zip when prompted. After both models finish, use the downloaded archive.

~~~sh
python -m leafy.v2.verify24 --results Leafy24-results.zip
python -m leafy.v2.inference24 photo.jpg
~~~

Verification checks manifest, parent hashes, model versions, validation scores and sampled logits. Weights and local reference banks remain under ignored artifacts. No deployment or scheduled workflows change.

## Source-aware threshold experiment

Run python -m leafy.v2.source24 after the original gate and cached replay are available. For each score, compute the fifth percentile separately for each validation cohort and use the lowest of the four thresholds. These cohorts group data by project version, without guaranteeing independent orchards. No replay or negative labels enter threshold fitting.

| Rejected images | Original | Source-aware |
|---|---:|---:|
| Known calibration | 104/1040 | 10/1040 |
| Supported replay | 351/412 | 90/412 |
| Unsupported mosaic replay | 25/25 | 2/25 |
| Held-out negative cases | 27/29 | 17/29 |

The relaxed variant misses too many unsupported images. It remains an offline experiment. Neither variant has been promoted. Replay results are exploratory because the earlier analysis informed this experiment.


## Reproduce the 437-photo comparison

With the verified checkpoints, prior local replay artifacts, original photos and cached CLIP vectors available, run the following commands. The final rendering step uses the Python Markdown package. The HTML is saved in the adjacent output folder.

~~~sh
python -m leafy.v2.views24
python -m leafy.v2.compare24
python -X utf8 -m leafy.v2.report24
~~~

The source ZIP SHA-256 is ef8fb63945492b52d0b7bafa366104f8a0baf3cac64460111dfea6fc5202daa1. Use the per-checkpoint hashes in gpu_results.json to verify the extracted files. The verifier expects a fresh gpu directory during import. Skip import when already verified.
