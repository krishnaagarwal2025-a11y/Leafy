# Leafy project handoff

**[Open the live Leafy app](https://leafy-apple-diagnosis.streamlit.app/)** · [Cloud checkpoint](#cloud-checkpoint) · [Remaining work](#continue-in-order) · [Analysis snapshot](results/REPORT.md)

## V2 continuation

**[Open expanded V2 GPU notebook in Colab](https://colab.research.google.com/github/krishnaagarwal2025-a11y/Leafy/blob/leafy-v2/experiments/v2/expanded/Leafy_V2_GPU.ipynb)** · [Expanded dataset & segmentation audit](experiments/v2/expanded/README.md) · [Phase 2 notebook](https://colab.research.google.com/github/krishnaagarwal2025-a11y/Leafy/blob/leafy-v2/experiments/v2/phase2/Leafy_GPU.ipynb) · [CPU pilot report](experiments/v2/README.md)

Work on `leafy-v2`. The public app and scheduled workflows use `main`. The V1 checkpoint below is a snapshot from branch creation. Check [main](https://github.com/krishnaagarwal2025-a11y/Leafy/blob/main/HANDOFF.md#cloud-checkpoint) for later automated updates.

### Completed V2 Phase 1 & 3 upgrades (ready for free T4 GPU training)

- **Expanded AppleLeaf9 + PlantVillage dataset ([details](experiments/v2/expanded/README.md)):** Screened 10,608 candidate images against frozen V1 (598) and all 1,821 Cornell Plant Pathology 2020 images using exact pixel SHA-256 + 4-variant dHash (Hamming ≤ 4). Excluded **1,363 Cornell overlaps**, **207 duplicates**, and **44 V1 overlaps** (0 cross-class conflicts).
  - **`manifest_6class.csv`:** **7,035 clean images** (`train`: **5,411**, frozen V1 `validation`: **90**, frozen V1 `test`: **90**, stratified `val_v2`: **812**, `test_v2`: **812**). PlantVillage studio images blended into `black_rot` (23.3%), `scab` (22.1%), and `rust` (8.5%) alongside `healthy` to reduce studio-background shortcut bias.
  - **`manifest_9class.csv`:** **8,117 clean images** (adds `brown_spot`: 381, `mosaic`: 367, `grey_spot`: 334; `train`: **6,169**, `val_v2`: **974**, `test_v2`: **974**).
- **Fixed disease-aware leaf segmentation (`leafy/v2/segment.py`):** Diagnosed the Phase 2 mask bug (legacy HSV mask hit **91.3% of PlantVillage** vs **8.3% of AppleLeaf9** and **0.0% of `powdery_mildew`**). Upgraded to CIELAB studio segmentation + symptom-aware GrabCut (dilation `0.045`, hole fill). On 247 audited train/val photos, **domain gap dropped 80.00 pp → 0.00 pp** and **class gap dropped 96.67 pp → 0.00 pp** (see `experiments/v2/expanded/segmentation_comparison.png`).
- **Upgraded V2 training, inference & novelty modules:** `leafy/v2/train.py` (`resnet18`, `efficientnet_b0`, `efficientnet_b3`, `convnext_tiny`, cosine LR, AMP, strict `--require-gpu`, logit export, 4-view TTA), `leafy/v2/quality.py` (quality checks, TTA, temperature scaling, ECE/NLL, OOD calibration), `leafy/v2/research_v2.py` (expanded CLIP/FAISS index, upgraded consensus failure detector, Grad-CAM, training curves), `leafy/v2/app_helpers.py`.
- **Unit tests:** **34/34 passing** (1 skipped for missing local V1 assets).
- **GPU training status — Stage A + `efficientnet_b3` measured on Tesla T4 ([RESULTS_T4.md](experiments/v2/expanded/RESULTS_T4.md)):**
  - Core 4 controlled ablation (`5,411` train, `812` `val_v2`, `812` `test_v2`, `90` frozen V1 test, `Tesla T4`, commit `58c1ab1`):
    - `resnet18 (original)`: V1 test **88.89%** (**90.00%** + TTA, `scab=0.733`), V2 test **96.80%** (**97.29%** + TTA), `179.0s`
    - **`resnet18 (masked, adaptive!)`**: V1 test **94.44%** (**95.56%** + TTA, `scab=0.897`, `pm=1.000`, `alt=1.000`), V2 test **97.91%** (+ TTA **97.91%**, `scab=0.973`), `1458.1s`
    - `efficientnet_b0 (original)`: V1 test **91.11%** (**91.11%** + TTA, `scab=0.769`), V2 test **96.67%** (**97.91%** + TTA), `218.2s`
    - **`efficientnet_b0 (masked, adaptive!)`**: V1 test **91.11%** (**94.44%** + TTA, `scab=0.867`, `pm=1.000`, `alt=1.000`), V2 test **96.80%** (**97.66%** + TTA), `1459.2s`
  - Stronger backbones:
    - **`efficientnet_b3 (original, 300px)`**: V1 test **94.44%** (**95.56%** + TTA), V2 test **97.66%** (**98.52%** + TTA, macro-F1 **98.59%**, ECE 0.0478), `1196.6s`
    - `convnext_tiny (original, 224px)`: reached **99.11% val macro-F1** (`99.02%` val acc, `0.0331` ECE) at epoch 11 before Colab hit max duration at epoch 13 (before ZIP download).
  - **Latest blocker (`2026-12-24`):** Google Colab's free-tier daily GPU allowance ran out (*"Your daily free of charge resource allowance has run out"*); the strict CUDA check refused CPU fallback. Use either Colab after quota resets OR free Kaggle GPU (**30 hrs/wk T4×2/P100** — see [KAGGLE_FREE_GPU_GUIDE.md](experiments/v2/expanded/KAGGLE_FREE_GPU_GUIDE.md)) to finish the remaining runs and download `leafy-v2-core-results.zip` + `leafy-v2-full-results.zip`.
  - **Completed locally (on `leafy-v2` only; `main` V1 remains live):**
    - Upgraded Streamlit `app.py` with non-blocking image quality checks, adaptive disease-aware leaf mask preview, CLIP visual similarity OOD warning (`< 0.62`), and auto-discovery of local V2 checkpoints (`artifacts/v2/expanded_runs/`) with temperature-scaled 4-view TTA.
    - Generated 4 publication charts under `experiments/v2/expanded/charts/` strictly from verified measured results and added the research-target progress tracker to `results/REPORT.md`.

### Get the files

```bash
git clone --branch leafy-v2 --single-branch https://github.com/krishnaagarwal2025-a11y/Leafy.git Leafy-V2
cd Leafy-V2
```

For an existing clean checkout, run `git fetch origin leafy-v2:refs/remotes/origin/leafy-v2`, then `git switch leafy-v2` and `git pull --ff-only origin leafy-v2`. Preserve local work if a switch would conflict. Use a fresh clone in that case.

The branch includes the source, tests, CPU results, manifests, mask audit and self-contained GPU notebook. No handoff archive is needed. The original CPU weights remain local. The Colab experiment starts from ImageNet weights. Use Python 3.13 locally with `python -m pip install -r experiments/v2/requirements.txt`. To run the entire repository test suite, install the root requirements as well.

### What has been measured

The five-epoch CPU pilot used 1,532 training photos. Epoch four won by validation macro-F1 for both CNNs. Test accuracy fell from 83.33% to 81.11% for ResNet-18 and from 82.22% to 78.89% for EfficientNet-B0. Both got 9/15 scab photos right. See `experiments/v2/paired.csv` for image-matched changes. Do not promote these checkpoints.

Phase 2 screened 750 [PlantVillage apple images](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color) and excluded 24 overlaps. The training counts are healthy 420, black rot 400, rust 386, scab 416, powdery mildew 320 and Alternaria leaf spot 316. The original 90 validation and 90 test images remain fixed. Each epoch draws 420 examples per class with repeat sampling, for 2,520 draws from 2,258 distinct training rows.

The color and contour mask replaced the background on 798 of 2,348 training and validation images. It kept 1,550 originals, including every powdery mildew example. This is mask usage, not segmentation accuracy. Inspect `experiments/v2/phase2/mask-audit.csv` for class and source bias. No GPU scores exist yet.

### Resume the free GPU experiment

1. Open [Leafy GPU in Colab](https://colab.research.google.com/github/krishnaagarwal2025-a11y/Leafy/blob/leafy-v2/experiments/v2/phase2/Leafy_GPU.ipynb). Select a free T4 GPU if available. Leave paid compute disabled. The first cell stops without CUDA. No API keys or Drive mount are needed.
2. Review and run the cells. They reconstruct the code, verify the manifest and download only training and validation photos. Compare ResNet-18 and EfficientNet-B0 with original versus masked inputs at 224 pixels, up to eight epochs per run. Each completed run refreshes `leafy-v2-results.zip`. Download it before the runtime expires. A fresh runtime loses unsaved files.
3. Choose the model and preprocessing using validation macro-F1 only. Archive the histories and checkpoints privately. For local evaluation, extract the results under `artifacts/v2/`, restore the held-out photos from the pinned manifest using `python -c "from leafy.v2.train import phase2_rows; from leafy.v2.data import collect; collect([r for r in phase2_rows()[0] if r['split']=='test'])"`. Then run `python -m leafy.v2.train --model resnet18 --phase2 masked --size 224 --evaluate` with the selected model and mode. Use `original` for the unmasked arm. Keep phase 2 outputs separate from the CPU pilot.
4. Compare scab recall, false healthy calls and per-class F1 with V1. Validate on screened Cornell images and independently labeled phone photos. Rebuild training-only retrieval and recalibrate trust and deferral on validation before considering a public release. Keep the existing V1 automation running independently.

## Current status

As of **23 December 2026**, the public demo, internal CNN experiments and screened Cornell CNN evaluation are complete. Qwen finished its first pass. Gemini is waiting for quota. The [latest main run checked](https://github.com/krishnaagarwal2025-a11y/Leafy/actions/runs/51216904398) and [Cornell run checked](https://github.com/krishnaagarwal2025-a11y/Leafy/actions/runs/51229986878) succeeded but skipped inference. Use the checkpoint below to track actual progress.

**V1 monitoring** — check [GitHub Actions](https://github.com/krishnaagarwal2025-a11y/Leafy/actions/workflows/leafy.yml) after the Gemini retry time. Compare the new counts with [progress.csv](results/progress.csv). Allow the hosted jobs to finish before starting manual recovery. While waiting, draft the methods and completed CNN results.

### Live demo and fallback

The public deployment runs [hosted/streamlit_app.py](hosted/streamlit_app.py) on `main` using Python 3.12 and [CPU dependencies](hosted/requirements.txt). Keep Streamlit secrets empty. The app uses the frozen CNN heads and training embeddings. It does not call Gemini or Groq or write to the research checkpoint.

Before presenting, open the link in a signed-out window and allow time for model downloads. Select each example and click **Analyze leaf**. These outcomes were verified on the hosted app.

| Example | Expected result | What to show |
| --- | --- | --- |
| Agreement | Retained healthy | Both CNN predictions and their Grad-CAM overlays |
| Corrected revision | Alternaria leaf spot revised to healthy | Five healthy neighbors and the second-look decision |
| Deferred human review | Initial rust prediction deferred | Conflicting evidence and no final class |

Grad-CAM explains each CNN’s initial choice. It does not outline lesions or explain a revised label. If hosting is unavailable, use the [local app](README.md#analyze-one-leaf) or [offline case studies](results/demo/README.md). The [deployment guide](README.md#deploy-the-public-demo) covers rebuilding the hosted app.

## Research question and progress

Can two vision models recognize six apple leaf conditions and use evidence from similar leaves to catch cases where both agree on a wrong diagnosis? The base paper motivates a GPT-4o and Qwen2.5-VL pair. Our free-tier Gemini and Qwen experiment changes the models and dataset, so report it as an adaptation. The [README](README.md) contains implementation details, dataset attribution, setup and reproduction commands.

| Stage | Completed work | Evidence |
| --- | --- | --- |
| Disease expansion | Added powdery mildew and Alternaria leaf spot to healthy, black rot, rust and scab. Frogeye leaf spot maps to black rot. | [Label mapping](leafy/__init__.py) |
| Data quality | Downloaded 100 images per class from pinned [AppleLeaf9](https://github.com/JasonYangCode/AppleLeaf9/tree/0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2) with seed 42. Removed two near duplicates or conflicts. Split 418 train, 90 validation, 90 test. | [Audit](results/data/processed/audit.json) and [manifest](results/data/processed/manifest.csv) |
| Baselines | Frozen ImageNet encoders and logistic regression on four and six classes. Estimated smoothed precision per predicted class from validation only. | [Predictions and reports](results/artifacts/baselines) and [trust](results/artifacts/trust/profiles.json) |
| Retrieval | Normalized CLIP ViT-B/32 embeddings, 512 dimensions. FAISS indexes training images only. Five neighbors for each held-out image. | [Neighbor records](results/artifacts/retrieval/neighbors.json) |
| Consensus failure | Flag matching predictions contradicted by the neighbor majority. Revised detector adds trust and risk checks. | [Original metrics](results/artifacts/consensus/metrics.json) |
| Selective re-evaluation | Use similarity-weighted evidence to select second looks. CNNs use alternate views. Cloud models receive their prior label and retrieval support. Retain, revise or defer. | [CNN decisions and metrics](results/artifacts/reevaluation) |
| Vision agents | Implemented GPT-4o and Ollama Qwen2.5-VL 7B. Only the local Qwen preview ran for this pair. It misclassified one healthy leaf and took roughly three minutes on CPU. GPT-4o requires separate API access. | [Agent code](leafy/agents.py) |
| Free cloud pair | Qwen 3.8 27B (Groq) first pass is **180/180 complete**; the live Gemini counts and retry time are in the checkpoint below. See [analysis report](results/REPORT.md) and checkpoint below. | [Qwen CSV](results/artifacts/agents/cloud/full/qwen-qwen3.8-27b.csv), [previews](results/artifacts/agents/cloud/preview) and [coverage](results/progress.csv) |
| Case-study demo | Offline CLI demo showing verified agreement, corrected revision, and deferred human-review cases with neighbors, scores, and cached VLM rationales. | [Demo report](results/demo/README.md) and [script](leafy/demo.py) |

## What can be reported now

| Model | Four-class test accuracy | Six-class validation accuracy | Six-class test accuracy | Six-class test macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | 76.67% | 93.33% | 82.22% | 82.17% |
| ResNet-18 | 86.67% | 81.11% | 83.33% | 83.43% |
| Qwen 3.8 27B (Groq, zero-shot, 180/180) | N/A | 56.67% | 41.11% | 37.33% |

See the [full analysis report](results/REPORT.md) for confusion matrices, calibration (ECE), a dated snapshot of partial Gemini metrics, Cornell field results, ablations, and limitations. See the [case-study demo](results/demo/README.md) for concrete agreement, revision, and deferral examples.

Validation selected EfficientNet-B0 as primary. On 90 test images the CNN pair agreed 71 times, including four shared errors. Both detectors caught one. False alarms fell from six to three, precision rose from 14.29% to 25%, and recall stayed at 25%. At equal flag counts the improvement disappeared.

The second pass revisited 52 test images. It retained 74 decisions, revised five and deferred 11 overall. Three mistakes were corrected and two correct answers were lost. On the **same 79 accepted images**, accuracy moved from 89.87% to 91.14% at 87.78% coverage. This is exploratory given the small split and repeated test inspection.

## Cloud checkpoint

GitHub Actions refreshes the block below. Paired counts refer to images with both first predictions. Final selective review requires additional responses on selected images.

<!-- progress:start -->
Updated 2026-12-22T10:23:00+00:00 locally (checkpoint exported). **53/180 paired**. The 234 cache records include the local Ollama preview.

| First pass | Healthy | Black rot | Rust | Scab | Powdery mildew | Alternaria leaf spot | Complete | Remaining | Earliest retry (UTC) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Gemini Helium | 19 | 8 | 8 | 6 | 6 | 6 | 53/180 | 127 | 2026-12-23T08:00:02+00:00 |
| Qwen 3.8 27B | 30 | 30 | 30 | 30 | 30 | 30 | 180/180 | 0 | Finished |

Partial coverage (Qwen 3.8 27B first pass complete; Gemini Helium awaiting daily quota reset). Paired review starts automatically after both first passes.
<!-- progress:end -->

## Continue in order

### 1. Monitor the hosted run or restore locally for recovery

The hosted jobs already have the saved answers. Skip local setup when monitoring them. For a fresh checkout or recovery, pull `main` first and preserve the existing splits and cached predictions.

Use PowerShell from the cloned repository root. The tested environment used Python 3.13. See [recorded versions](results/versions.txt) for package details. Use the same Pillow version where possible because JPEG bytes affect cache matches.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m leafy.download --per-class 100
.venv\Scripts\python.exe -m leafy.prepare
.venv\Scripts\python.exe -m leafy.handoff restore
.venv\Scripts\python.exe -m leafy.agents --progress
```

Verify the split against the saved manifest. Compare the restored counts with the checkpoint above. The progress check is offline. If counts differ, check the dataset, Pillow version and prompt before using API quota. Restore preserves existing files. Use a clean checkout if switching datasets. This shortcut restores saved neighbor records. To rebuild the FAISS index and CNN models, run the [full local sequence](README.md#set-up-and-run).

### 2. Finish the remaining Gemini first passes

The hosted workflow checks every 30 minutes, skips providers until their UTC deadlines in `results/retry.json`, and processes up to 12 new images per eligible provider. It verifies the 180 pinned source images, restores the answers, checks the cache, runs tests and publishes results on main. It disables its schedule after verifying the final push. The workflow uses repository Actions secrets `GEMINI_API_KEY` and `GROQ_API_KEY`. Check the Actions tab for failures. Start a manual workflow run there to retry after a deadline.

Use these local commands only if the workflow is disabled.

Create personal keys in [Google AI Studio](https://aistudio.google.com/apikey) and [Groq Console](https://console.groq.com/keys). Copy `.env.example` to `.env` if absent and fill the two values privately. Check free-tier limits. Only use public dataset images. Never commit credentials. A cached preview does not validate a new key.

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
# Fill .env before continuing. Run each provider separately.
.venv\Scripts\python.exe -m leafy.agents --agent gemini --full
.venv\Scripts\python.exe -m leafy.agents --agent groq --full
.venv\Scripts\python.exe -m leafy.agents --progress
```

Skip any provider already at 180/180. Wait for the indicated reset before rerunning the affected command. Successful results are reused. For another handoff, stop at a batch boundary, pull the latest results, restore, then run `python -m leafy.handoff export` with the virtual environment active. Review and commit the updated answers and progress together. Coordinate exports to avoid conflicting snapshots.

### 3. Run paired selective re-evaluation

Once both providers reach 180, the next scheduled job selects cases with the existing evidence rules. Each eligible provider can complete up to 12 new rechecks per run. The workflow stores answers in `results/answers.json`, review counts in `results/rechecks.json` and independent UTC retry deadlines in `results/retry.json`. The progress command tracks first passes only.

Only after every selected image has both second opinions does the workflow publish [final outputs](results/artifacts/agents/cloud/full/). Trust and the risk cutoff use validation only. The schedule stops after the separate comparison job verifies its own push.

For local recovery only, disable the workflow, restore the latest checkpoint and run the following command.

```powershell
.venv\Scripts\python.exe -m leafy.agents --agent cloud --full
```

Check `artifacts/agents/cloud/full/` for both prediction CSVs, trust.json, evidence.json, decisions.csv and metrics.json. Verify 90 validation and 90 test decisions. Copy reviewed final outputs to the corresponding results folder for sharing.

### 4. Automated comparisons and write-up

The [research report](results/research/README.md) starts with the real CNN results. After the guided review, the workflow publishes the original comparisons and continues with a separate prompt experiment. Each selected image receives one additional successful second opinion per provider without neighbor information. This costs up to 180 additional requests per provider under the same quota limits. The guided results remain unchanged.

The workflow tracks this stage in `results/no_prompt.json` and reuses the same cache and independent retry deadlines. It records elapsed seconds for successful new provider requests in `results/request_times.json`. Earlier requests have no timing data. After both prompt conditions finish, `python -m leafy.research` adds cloud results, latency summaries, full risk–coverage curves and budget-matched tables to the report. The workflow verifies the final push before disabling itself. A failed offline report can retry without more model calls.

The paper-inspired reference uses reliability-weighted voting instead of the paper's LLM judge. Compare it with the no-retrieval rule to isolate the prompt under that baseline. Compare Leafy with the no-prompt-evidence arm to isolate the prompt while retaining the controller. Neither is a replication of the original dataset or models.

The offline job runs `python -m leafy.comparison` after the paired results are on main. It verifies that replay reproduces the full CNN and cloud decisions, then publishes `results/comparison/README.md`, four PNG charts and five CSV tables. If this stage fails, the next run retries it without API calls.

The decision-rule ablations reuse the saved model answers. Removing the retrieval score does not undo evidence already supplied in the prompt. Four-versus-six-class training comparisons apply to the CNNs only. For the final write-up, review the following items.

1. Compute individual cloud accuracy, macro-F1, class recall, confusion matrices and calibration from the prediction CSVs. Highlight both added diseases. Compare the original four labels on identical images.
2. Compare raw agreement, majority conflict, risk gating and selective re-evaluation. Report shared errors caught and missed, false alarms, matched flag counts, revisions, lost correct answers, deferrals and accuracy at matched coverage.
3. Tune only on validation. Check for source overlap before an independent field evaluation. AppleLeaf9 includes Plant Pathology Challenge material. Seek a fresh holdout for stronger claims.
4. Rehearse the [three verified examples](#live-demo-and-fallback). Finish the report and slides with methods, limitations, citations and reproducible commands. If time runs short, present completed CNN results and explicitly label cloud coverage as partial.

### 5. Cornell field evaluation

See the [protocol](README.md#cornell-field-evaluation) and [field report](results/cornell/README.md).
The frozen CNN evaluation covered 1,559 eligible images. Of 1,327 accepted decisions, revisions fixed 58 errors and lost 65 correct answers. Accuracy on those same images fell from 77.17% to 76.64%. The CNN and retrieval run is independent of the API queue. The cloud field
workflow checks hourly and waits until both the field metrics and the
main study's latency table exist. It needs 45 initial predictions and at
most 45 selective rechecks per provider. It reuses the existing GitHub
secrets. Retry times and saved answers live in `results/cornell/cloud/checkpoint.json`.
Do not mix these predictions into the internal 90/90 split. Shared source
material limits generalization claims even after overlap screening.

### 6. Final submission checks

- Verify that the [Cornell cloud workflow](https://github.com/krishnaagarwal2025-a11y/Leafy/actions/workflows/cornell-cloud.yml) publishes the 45-image comparison. Report it separately from the full Cornell CNN study and the internal test set.
- Refresh [the analysis snapshot](results/REPORT.md), README and this handoff using published metrics. Include results for powdery mildew and Alternaria leaf spot separately. Record any missing runs and avoid claims about either added disease from the three-class Cornell sample.
- Run the tests, check chart and table links, and confirm that the public app still works signed out. Save the final Git commit in the submission.

## Repository boundaries

The repository includes source, tests, manifests, predictions, evidence, metrics, validated model answers and [frozen classifier parameters and CLIP vectors](results/frozen/). Keep raw photos, virtual environments, logs, downloaded encoder weights, FAISS indexes and private keys out of Git. The original reference PDFs and course documents are outside this repository.
