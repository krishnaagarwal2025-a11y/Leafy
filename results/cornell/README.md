# Cornell Plant Pathology 2020 field evaluation

This evaluates the frozen CNN pair and training-only CLIP retrieval. The labeled competition training partition serves only as a field evaluation set. The competition test labels are unavailable.

Of 1821 photos, 91 had mixed diagnoses. Screening excluded 159 exact or near matches to AppleLeaf9 and removed duplicate or conflicting Cornell photos.

Eligible images by class — healthy 405, rust 576, scab 578.

| Set | Method | Accepted / total | Coverage | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| internal | efficientnet_b0 | 45/45 | 100.00% | 80.00% | 85.47% |
| internal | resnet18 | 45/45 | 100.00% | 84.44% | 88.54% |
| internal | final | 40/45 | 88.89% | 95.00% | 96.15% |
| field | efficientnet_b0 | 1559/1559 | 100.00% | 72.42% | 73.63% |
| field | resnet18 | 1559/1559 | 100.00% | 65.11% | 66.12% |
| field | retrieval | 1559/1559 | 100.00% | 66.84% | 63.89% |
| field | final | 1327/1559 | 85.12% | 76.64% | 72.22% |

On the same accepted field images, accuracy moved from 77.17% to 76.64%. The controller revised 150 decisions and deferred 232 for human review.

All six outputs remain possible. Predictions outside the three shared diagnoses count as errors. Macro-F1 averages the shared classes. Internal and field class proportions differ. The primary model, trust profiles and risk cutoff were fixed using Leafy validation data.

AppleLeaf9 incorporates related source material. Exact pixel matching and 64-bit difference hash screening (distance ≤4, including flips) reduce overlap but cannot prove orchard, leaf or source independence. Treat this as a screened field evaluation.

[Source paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526434/) · [Pinned mirror](https://huggingface.co/datasets/InriaXagriscienceFM/apple_plant_pathology_2020_fgvc7_classification/tree/7635bc2638ff7b7ab056c8111744810f7d38f6d0) · [Audit](audit.json) · [Exclusions](audit.csv) · [Metrics](metrics.json) · [Decisions](decisions.csv)
