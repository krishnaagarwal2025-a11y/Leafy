# Leafy

**Current release · [Live V2 demo](https://leafy-apple-diagnosis.streamlit.app/) | [Field results through V2.8](FIELD_RESULTS.md) | [Handoff](HANDOFF.md)**

V2 remains deployed. On 412 supported field photos, V2 gave 90 correct diagnoses and 17 wrong ones. The V2.8 research candidate made fewer errors but answered only 70 photos, with 67 correct. Its 95.7% accuracy applies only to those 70 answers. The other 342 photos were deferred.

**Final Submission** · **[FINAL_SUBMISSION.md](FINAL_SUBMISSION.md)** · [Release `v2.0-kaggle-t4`](https://github.com/krishnaagarwal2025-a11y/Leafy/releases/tag/v2.0-kaggle-t4) · [RESULTS_T4.md](experiments/v2/expanded/RESULTS_T4.md) · [Open V2 Notebook in Colab](https://colab.research.google.com/github/krishnaagarwal2025-a11y/Leafy/blob/main/experiments/v2/expanded/Leafy_V2_GPU.ipynb)

**[Try Leafy V2 in your browser](https://leafy-apple-diagnosis.streamlit.app/)** · [Teammate handoff](HANDOFF.md) · [Analysis snapshot](results/REPORT.md) · [Offline demo](results/demo/README.md)

Leafy V2 classifies apple leaf photos into six categories (with a 9-class research extension) using fine-tuned **ConvNeXt-Tiny + EfficientNet-B3** (validation-fitted temperature scaling + 4-view TTA) and **CLIP ViT-B/32** retrieval over 5,411 deduplicated training leaves to catch shared errors, flag OOD inputs, and selectively retain, revise, or defer predictions. The two added core diseases are **powdery mildew** and **Alternaria leaf spot**.

Choose **Example** or **Upload**, then **Analyze leaf**. Open **Grad-CAM** to inspect each model’s heatmap or **Similar leaves** to see the five nearest training examples. The public demo works without signing in, uses zero API keys, and downloads verified weights from GitHub Release [`v2.0-kaggle-t4`](https://github.com/krishnaagarwal2025-a11y/Leafy/releases/tag/v2.0-kaggle-t4) (with optional `resnet18_masked` + adaptive mask previews when OpenCV is installed locally). Gemini and Qwen run separately in the V1 research workflows.

## Project status

Snapshot from **23 December 2026**. See the [automatically updated checkpoint](HANDOFF.md#cloud-checkpoint) for newer counts.

| Area | Verified result |
| --- | --- |
| Public app | Deployed on Streamlit Community Cloud. Tested agreement, corrected revision and deferral. Verified signed-out access, both Grad-CAM controls and five retrieved neighbors. |
| AppleLeaf9 | Completed four- and six-class CNN baselines, validation-only trust estimates, CLIP/FAISS retrieval, consensus detectors and selective review. The six-class split has 418 training, 90 validation and 90 test images. |
| CNN comparisons | On the same 79 accepted test images, accuracy rose from 89.87% to 91.14%. Eleven were deferred. [Matched review budgets and risk–coverage curves](results/research/README.md) are available. |
| Cornell field evaluation | On 1,327 accepted images out of 1,559, accuracy fell from 77.17% to 76.64% after review. The [field study](results/cornell/README.md) covers healthy, rust and scab. Possible source overlap limits generalization claims. |
| Cloud experiments | Qwen completed 180/180 first passes. Gemini completed 53/180, leaving 127. Only 53 images have both first predictions. Paired selective review is pending. |

### Leafy V2 production status (complete on `main`)

**Live public app switched to Leafy V2** (`convnext_tiny` + `efficientnet_b3` + `CLIP ViT-B/32` via GitHub Release [`v2.0-kaggle-t4`](https://github.com/krishnaagarwal2025-a11y/Leafy/releases/tag/v2.0-kaggle-t4), SHA-256 verified, zero API keys). All **8 Leafy V2 models**, CLIP/FAISS retrieval, selective re-evaluation, **untouched Cornell Plant Pathology 2020 (`n=1,559`)**, **OOD rejection eval (`n=60` non-leaf)**, and **calibrated/matched-coverage analyses** are **COMPLETE** (see [FINAL_SUBMISSION.md](FINAL_SUBMISSION.md), [RESULTS_T4.md](experiments/v2/expanded/RESULTS_T4.md), and [Report §10](results/REPORT.md#10-leafy-v2--complete-measured-tesla-t4-gpu-results)):
- **Expanded & deduplicated datasets:** 6-class = **7,035** (`5,411` train / `812` val / `812` test); 9-class = **8,117** (`6,169` train / `974` val / `974` test); **1,363 Cornell overlaps**, **207 duplicates**, and **44 V1 overlaps** removed (`0` conflicts).
- **Disease-aware adaptive segmentation (`leafy/v2/segment.py`):** `0.00 pp` domain & class gap (vs legacy `82.0 pp` / `64.0 pp`), lifting untouched external Cornell `scab` recall **`+14.71 pp` on `resnet18`** (`44.98% → 59.69%`) and **`+21.10 pp` on `efficientnet_b0`** (`25.61% → 46.71%`).
- **Top measured results:** `convnext_tiny` achieved **96.67%** on frozen V1 test (`n=90`, +TTA), **98.77%** on V2 test (`n=812`, +TTA), **98.25%** on 9-class V2 test (`n=974`), and **81.01%** full-cov / **96.19%** selective acc on Cornell (`60.55%` cov, `85.47%` shared-error recall). At matched V1 Cornell coverage (`85.12%`, `n=1,327`), V2 `orig` reached **`84.18%`** (`scab`: **`51.31%`**) and V2 `masked` reached **`79.13%`** (`12` fixed / `2` lost, `scab`: **`46.69%`**) vs V1 **`76.64%`** (`scab`: `34.10%`).
- **Calibration, OOD & Phase 3–5 artifacts (`experiments/v2/expanded/final_artifacts/`):** temperature scaling cut `test_v2_tta` ECE **5×–17×** (`0.003–0.009`); non-leaf OOD rejection hit **AUROC `1.0000` (CLIP sim)** / **`0.9994` (free energy)** / **`0.9971` (MSP)** (`100%` of `60` OOD caught); `18` Grad-CAM overlays, `14` confusion matrices, risk–coverage curves (`AURC 0.0011`), training curves, latency, and 6-vs-9-class comparison.
- **Notebook:** [Leafy_V2_GPU.ipynb](https://colab.research.google.com/github/krishnaagarwal2025-a11y/Leafy/blob/main/experiments/v2/expanded/Leafy_V2_GPU.ipynb) (20 KB, Colab + Kaggle compatible, clones `main`).

### Remaining work

1. [GitHub Actions](https://github.com/krishnaagarwal2025-a11y/Leafy/actions/workflows/leafy.yml) resumes Gemini as quota allows, then runs paired review. Verify 90 validation and 90 test decisions before reporting final cloud results.
2. Check the automated comparison tables, charts and ablations, including second opinions without retrieval evidence, matched coverage and latency. The [Cornell cloud workflow](https://github.com/krishnaagarwal2025-a11y/Leafy/actions/workflows/cornell-cloud.yml) then evaluates 45 field images.
3. Finalize the semester report and presentation. Compare both added diseases separately, discuss missed shared errors and the decline on Cornell, and label any unfinished experiments as partial. See the [ordered handoff](HANDOFF.md#continue-in-order).

## Deploy the public demo

The [live deployment](https://leafy-apple-diagnosis.streamlit.app/) tracks `main`. Use these steps only to recreate it.

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub as a repository admin. Select **Create app**, **Yup, I have an app**, then **Paste GitHub URL**.
2. Paste `https://github.com/krishnaagarwal2025-a11y/Leafy/blob/main/hosted/streamlit_app.py`.
3. In **Advanced settings**, choose **Python 3.12** and leave secrets empty. The [hosted dependencies](hosted/requirements.txt) use Linux x86-64 CPU wheels for that interpreter. Keep the app public and select **Deploy**.
4. Open the assigned URL in a private browser window. Analyze the first example, check both Grad-CAM overlays and five neighbors, and try the deferred case. The first analysis downloads weights. Share the URL once this check passes.

Visitors send uploads to the Streamlit server. The public entry point disables external model opinions even if provider keys are configured. The app retrieves public examples and neighbors by dataset path. It never needs the research API secrets. Free apps [sleep after inactivity](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) and may need time to wake up. If the build fails, check the Python version and entry point in the app settings and inspect the deployment logs.

## Analyze one leaf

From the repository root in PowerShell, use the existing environment or set up a fresh one.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.fileWatcherType=none
```

Open [Leafy locally](http://localhost:8501), choose an example or upload a JPEG, PNG or WebP photo and select **Analyze leaf**. Use one centered apple leaf. Files must be still images up to 12 MB and 24 megapixels, at least 32 pixels on each side. There is no non-leaf or unknown-class detector.

The local pipeline needs no API keys or training. It uses the checked-in classifier parameters, training embeddings and validation settings. On a fresh machine the first analysis downloads the ImageNet encoders and pinned CLIP model. Public examples and neighbor previews use local data when available, otherwise verified AppleLeaf9 downloads. For a disconnected demo, first run `python -m leafy.download --per-class 100` and analyze an example while online. The app keeps the current analysis in session memory. It does not add uploaded photos to the experiment folders.

### Command line

```powershell
.venv\Scripts\python.exe -m leafy.inference "C:\photos\leaf.jpg" --out artifacts/inference/example
```

The output directory receives analysis.json, two center crops and two Grad-CAM PNGs. Choose a different output directory to preserve earlier files. Each heatmap uses the gradient of the CNN's predicted class logit through the fitted scaler and logistic head with respect to its last spatial feature map. Positive activations are normalized independently. A zero map has no positive contribution. The map describes the first-pass crop, not the revised label, lesion boundaries or a cloud model.

The Cloud tab is optional. For a trusted local session only, configure `.env` as described below and set `$env:LEAFY_ENABLE_CLOUD = "1"` before starting Streamlit. Confirm each upload before requesting cloud opinions. The CLI equivalent is `--cloud`. This sends a re-encoded JPEG up to 512 pixels to Google and Groq, uses API quota and may incur charges depending on the account. Separate cloud opinions do not change the CNN decision, call the paired research workflow or write to its cache. Keep the option disabled on a shared server.

To exercise the real app with the dataset and weights present, set `$env:LEAFY_TEST_MODELS = "1"` and run `.venv\Scripts\python.exe -m unittest discover -s tests -v`. The test checks the recorded agreement, revision and deferral, heatmaps, invalid inputs and an uploaded example.

## Dataset and classification baselines

Leafy extends the original four classes (healthy, black rot, rust, scab) with
powdery mildew and Alternaria leaf spot. The first experiments use a reproducible
sample from [AppleLeaf9](https://github.com/JasonYangCode/AppleLeaf9). The source
labels and Leafy labels are mapped in `leafy/__init__.py`. Frogeye leaf spot is
the leaf symptom of apple black rot, as described by
[Penn State Extension](https://extension.psu.edu/pome-fruit-disease-black-rot-and-frogeye-leaf-spot).

The first two models are EfficientNet-B0 and ResNet-18. Each uses frozen
ImageNet features and a logistic-regression classification head trained on the
Leafy training split. These serve as local ML baselines for the later
vision-language agent experiments. No API keys are needed for this milestone.

### Set up and run

From the repository root in PowerShell, use Python 3.11 or newer with a
compatible PyTorch and torchvision pair.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m leafy.download --per-class 100
.venv\Scripts\python.exe -m leafy.prepare
.venv\Scripts\python.exe -m leafy.baseline --model efficientnet_b0
.venv\Scripts\python.exe -m leafy.baseline --model resnet18
.venv\Scripts\python.exe -m leafy.trust
.venv\Scripts\python.exe -m leafy.retrieval
.venv\Scripts\python.exe -m leafy.consensus
.venv\Scripts\python.exe -m leafy.reevaluate
```

The first download and pretrained weights require internet access. For a CPU
machine, the default four PyTorch threads and batch size of eight keep the
workload manageable. The data download pins a source revision and verifies the
Git blob hash for each image. Raw images and generated artifacts stay local
under the ignored `data/` and `artifacts/` folders.

### What to inspect

| Output | Meaning |
| --- | --- |
| `data/raw/appleleaf9/source_manifest.csv` | Original file path, source revision, class and integrity hash for every selected image |
| `data/processed/audit.json` | Counts after validation and duplicate checks |
| `data/processed/manifest.csv` | Fixed train/validation/test membership |
| `artifacts/baselines/<model>/<four_class or six_class>/metrics.json` | Accuracy, macro-F1, per-class metrics and confusion matrix |
| `artifacts/baselines/<model>/six_class/predictions.csv` | Validation/test predictions and probabilities for later decision experiments |
| `artifacts/trust/profiles.json` | Class-specific validation trust for each trained baseline |

The split is approximately 70/15/15 within each label. Exact decoded-image
duplicates and very similar difference hashes are checked before splitting.
This is an initial screening step. Different photographs of the same leaf
and other source-related near duplicates may remain. Inspect samples and
source provenance before making final generalization claims.

The four- and six-class runs use identical membership for the four shared
classes. Compare accuracy on those same shared test images, and use the
six-class classification report to measure performance on the new diseases.
The published paper's metrics are a reference on a different dataset.
AppleLeaf9 incorporates Plant Pathology Challenge material. The Cornell
evaluation screens for duplicate images. It cannot establish that the
orchards, leaves or sources are independent.

### Cornell field evaluation

The [field workflow](https://github.com/krishnaagarwal2025-a11y/Leafy/actions/workflows/cornell.yml) publishes the
[screening audit and field results](results/cornell/README.md) to main.
It runs on changes to the evaluator, its dependencies or frozen assets.
Use **Run workflow** for an explicit rerun. No Kaggle token is required.

The [Cornell study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526434/)
describes the [2020 competition](https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7/data).
We use the 1,821 labeled photos from a
[pinned public mirror](https://huggingface.co/datasets/InriaXagriscienceFM/apple_plant_pathology_2020_fgvc7_classification/tree/7635bc2638ff7b7ab056c8111744810f7d38f6d0).
The source calls these photos train. Leafy only evaluates on them.
Mixed diagnoses are excluded. Exact pixel hashes and difference hashes
within four bits, including mirrored and flipped variants, screen against
all 598 AppleLeaf9 split members and within Cornell. Audit IDs refer to
zero-based rows of the pinned file. No raw photographs are committed.

The two six-class heads in `results/frozen/` contain the original fitted
scaler statistics, coefficients, intercepts and labels as NumPy arrays.
The 418 normalized CLIP vectors follow the saved training manifest order.
The evaluator reconstructs the training-only FAISS index, uses fixed
ImageNet encoders and reuses Leafy's validation trust and cutoff. Compare
coverage alongside accuracy. The accepted subset may have a different
class distribution. Predictions outside healthy, rust and scab are errors.

To reproduce the CPU run in Python 3.13 from the repository root, use
the following commands. The images and pretrained weights download locally.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
python -m pip install -r requirements-cornell.txt
python -m leafy.cornell
```

The separate [cloud field workflow](https://github.com/krishnaagarwal2025-a11y/Leafy/actions/workflows/cornell-cloud.yml)
waits for the main research report and the Cornell audit. It ranks eligible
photos within each class by SHA-256 of the string `42:<image SHA-256>`
and chooses 15 per class. This keeps the comparison independent of model
performance. It sends resized pixels to Gemini and Groq and reuses the
original prompts and frozen internal calibration. It publishes a separate
checkpoint under `results/cornell/cloud/` and compares the CNN and cloud
systems on those same 45 images. It stops after verifying publication.

### Initial measured results

The sample with seed 42 contained 600 source images. Duplicate screening
left 598 images (418 train, 90 validation and 90 test). Each six-class
validation and test split has 15 images per class. The first runs on CPU
produced these values:

| Model | Four-class test accuracy | Six-class validation accuracy | Six-class test accuracy | Six-class test macro-F1 | Six-class test accuracy on the original labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | 76.67% | 93.33% | 82.22% | 82.17% | 78.33% |
| ResNet-18 | 86.67% | 81.11% | 83.33% | 83.43% | 86.67% |

The two added diseases had these test F1 scores:

| Model | Powdery mildew | Alternaria leaf spot |
| --- | ---: | ---: |
| EfficientNet-B0 | 0.897 | 0.848 |
| ResNet-18 | 0.857 | 0.846 |

Both new diseases were represented and recognized in this small sample.
Treat these as preliminary baselines for this split. For subsequent
comparisons, model selection should use validation results.

### Class-specific model trust

The trust module counts how often each model is correct when it predicts a
given class on validation images. With one prior success and one prior
failure, trust is (correct + 1) / (predicted + 2). Test predictions are
excluded when fitting trust. The saved sample counts show how much evidence
supports each estimate.

### CLIP retrieval and consensus failure detection

Run retrieval and consensus after both six-class baselines. Rebuild retrieval
whenever the prepared manifest changes. The first run loads the pinned
[CLIP ViT-B/32 image encoder](https://huggingface.co/openai/clip-vit-base-patch32)
(about 605 MB for the full checkpoint). Inference runs locally.

The encoder projects each image into 512 dimensions. After L2 normalization,
FAISS inner products equal cosine similarities. The exact search index
contains training images only. Each validation and test image gets five
neighbors, with paths, labels and similarities in
`artifacts/retrieval/neighbors.json`. Search the saved index with a new image
from the repository root using the following command.

```powershell
.venv\Scripts\python.exe -m leafy.retrieval --query "C:\photos\apple-leaf.jpg"
```

The consensus check matches the two saved predictions by image path and
verifies split and label consistency. It applies a fixed rule before scoring
the decisions against the ground truth.

| Status | Meaning |
| --- | --- |
| `disagreement` | The classifiers predict different labels. This case needs separate arbitration. |
| `review` | Both agree and at least three of five neighbors support the same competing label. |
| `unflagged_agreement` | Both agree and the neighbors lack a competing majority. The prediction can still be wrong. |

Inspect `artifacts/consensus/decisions.csv` for individual cases and
`artifacts/consensus/metrics.json` for validation and test results. Flag
precision measures how often flagged agreements were wrong. Shared-error
recall measures how many wrong agreements received a flag. An undefined
ratio appears as JSON null. The detector preserves the original labels.
Its votes are unweighted, so even distant neighbors can trigger a review.

On the initial seed-42 sample, the fixed detector produced the following counts.

| Split | Agreements | Shared errors | Flagged | Errors caught | Correct agreements flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 70 | 1 | 4 | 0 | 4 |
| Test | 71 | 4 | 7 | 1 | 6 |

Test flag precision was 1/7 (14.3%) and shared-error recall was 1/4 (25%).
The flagged shared error was a scab image that both classifiers labeled
healthy. Retrieval favored rust. This case illustrates why a flag requests
review and leaves the diagnosis unresolved.

### Evidence-guided selective re-evaluation

Run `python -m leafy.reevaluate` from the project environment after retrieval
and both six-class baselines. It reads the saved classifier heads, images,
predictions and nearest neighbors. It recomputes class trust from validation
predictions and uses the more accurate validation model as the initial answer.

Recheck disagreements, competing neighbor majorities, either model below
80% confidence, or initial retrieval support below 65%. Retrieval support
is the share of five neighbor votes weighted by a softmax of cosine similarity
with temperature 0.05. Both encoders see a padded full image and its mirror.
For each class, average the new probabilities within each model, multiply
by its class trust, then average across models. Combine this score with
retrieval support using weights of 80% and 20%.

Risk is one minus the initial label's combined support (70%) and its
first-pass confidence weighted by trust (30%, counting dissent as zero).
Halve risk if the neighbors give the initial label at least half the vote.
Stable cases skip the second pass and receive zero risk. The flag threshold
is the validation agreement risk's 90th percentile with a floor of 0.5.

Revisions require a different winner with a score advantage of at least
0.15, support from at least two of the four new views and at least 60%
retrieval support. An agreement is flagged only when a competing majority
exists and either model has class trust below 0.75 or risk reaches the cutoff.
Only flagged agreements can be revised. Unresolved flags and high-risk
disagreements go to human review with an empty final label. Other cases
retain the initial diagnosis.

In `artifacts/reevaluation/`, inspect `evidence.json` for individual view
probabilities, `decisions.csv` for actions and `metrics.json` for comparisons.
The detector flag measures agreement risk before revision. Human deferrals
also include unresolved disagreements. The matched-count metric ranks
flagged agreements first, then by risk at the original flag count for evaluation only.
Compare initial and final errors on the same accepted images. Validation
results reflect calibration data, and the small test set has been inspected
during development. Confirm findings on fresh images before generalizing.

### Gemini Helium and Qwen 3.8 27B (free cloud API pair)

Both cloud agents classify the same six diseases and feed the existing
retrieval, trust, consensus detection and selective re-evaluation controller.
Gemini uses `gemini-helium` through Google's Interactions API. Qwen uses
`qwen/qwen3.8-27b` through Groq's chat completions API.

1. Sign in at [Google AI Studio](https://aistudio.google.com/apikey),
   choose **Create API key**, and select or create a project on the free tier.
2. Sign in at [GroqCloud](https://console.groq.com/keys), choose
   **Create API Key**, and copy the key for your free-tier project.
3. Create or open `.env` in the Leafy repository root beside `requirements.txt`.
   Paste each key after its equals sign and save. Git ignores this local file.
   Existing environment variables take precedence.

```dotenv
GEMINI_API_KEY=
GROQ_API_KEY=
```

Run the preview from the repository root in PowerShell.

```powershell
.venv\Scripts\python.exe -m leafy.agents --agent cloud
```

The preview sends one validation image to each service. To test just one
provider, use `--agent gemini` or `--agent groq`. For the complete paired
experiment, use the command below.

```powershell
.venv\Scripts\python.exe -m leafy.agents --agent cloud --full
```

The full experiment makes 180 initial requests per provider and up to
180 additional requests per provider for selective re-evaluation.
Stay on the free plans to avoid paid API usage. Check your active quota in
[Google AI Studio](https://aistudio.google.com/rate-limit) and the
[Groq rate limits](https://console.groq.com/docs/rate-limits). Groq lists
100 requests and 200,000 tokens per day on its free plan for Qwen 3.8 27B.
Each image uses 2,048 input tokens on Groq, so the token quota may be
reached first. The full experiment can take several quota windows.

Leafy retries short rate limits and reports when a longer interruption
requires resuming after a quota reset. Rerun the same command to reuse
successfully cached first- and second-pass answers. The cache keys include
the model, image and prompt. Preview CSVs are in
`artifacts/agents/cloud/preview/`, and the complete predictions, trust,
evidence, decisions and metrics will be in `artifacts/agents/cloud/full/`.

Gemini uses minimal thinking and Qwen uses instruct mode to limit token
usage. Both receive a resized 512-pixel JPEG and the six-label schema.
Their confidence scores are self-reported. Measure their disease-specific
accuracy, macro-F1 and calibration before selecting a final model.
The cloud requests contain the public dataset image pixels, and the
reevaluation request includes weighted neighbor labels. Google states that
free-tier requests may be used to improve its products.
[Gemini model documentation](https://aistudio.google.com/docs/models/gemini-helium)
and [Groq Qwen model documentation](https://console.groq.com/docs/model/qwen/qwen3.8-27b)
describe the available features.

### GPT-4o and Qwen2.5-VL 7B

Run these commands after preparing the images and building the retrieval
index. The agents use the validation and test queries from that index.
Install [Ollama](https://ollama.com/download) and start its local server.

```powershell
ollama pull qwen2.5vl:7b
.venv\Scripts\python.exe -m leafy.agents --agent qwen
```

If Ollama reports a CPU_REPACK allocation failure, run a separate local
server in another PowerShell window with these session-only settings.

```powershell
$env:OLLAMA_HOST = '127.0.0.1:12579'
$env:LLAMA_ARG_REPACK = '0'
ollama serve
```

Set `$env:LEAFY_OLLAMA_PORT = '12579'` in the Leafy terminal before running
the agent commands. Stop the extra server with Ctrl+C when finished.
Leafy requests memory-mapped weights and a 2048-token context.

The default preview uses one validation image. GPT-4o requires a funded
OpenAI API account with model access. In PowerShell 7 you can enter the
key at a masked prompt for this session.

```powershell
$env:OPENAI_API_KEY = Read-Host "OpenAI API key" -MaskInput
.venv\Scripts\python.exe -m leafy.agents --agent gpt
```

GPT-4o sends a resized JPEG to the OpenAI API and incurs API charges.
Qwen runs on localhost. To run the entire paired experiment, use
`.venv\Scripts\python.exe -m leafy.agents --agent both --full`.
For the current 180 images, budget up to 180 first calls and 180 second
calls per provider. A single-agent full run writes only that agent's CSV.
Successful answers are cached by provider model, image, schema and prompt.
Repeat the command to resume. Use a fresh cache when switching model builds.

Both agents independently score the six labels and give a brief visual
rationale. Normalized scores are self-reported and can be miscalibrated.
The paired run estimates trust from validation predictions, selects the
primary agent and applies the same gates as the CNN controller. Selected
cases receive one second call per agent with the image, that agent's own
initial answer and the five neighbors' weighted label support. Both agents
must back the alternative to meet the two-vote revision rule.

Find preview predictions in `artifacts/agents/preview/` and full predictions,
trust scores, evidence, decisions and metrics in `artifacts/agents/full/`.
The [base paper](https://doi.org/10.1109/ACCESS.2026.3662282) motivates the
agent pair. Leafy uses its own six-class prompts, dataset and controller.

The completed **zero-shot `qwen/qwen3.8-27b` (Groq, 180/180)** first pass achieved **56.67%** validation accuracy (`49.79%` macro-F1, ECE `0.2175`) and **41.11%** test accuracy (`37.33%` macro-F1, ECE `0.3630`), with strong `powdery_mildew` recognition (`0.786` test F1) and `0.000` recall on `alternaria_leaf_spot`. See the [live checkpoint](HANDOFF.md#what-can-be-reported-now) for Gemini progress and the [analysis snapshot](results/REPORT.md) and [case-study demo](results/demo/README.md).

Run the offline case-study demo (no API keys required):

```powershell
.venv\Scripts\python.exe -m leafy.demo
.venv\Scripts\python.exe -m leafy.demo --output results/demo/README.md
```

### Automated final comparisons

[Matched review budgets and risk–coverage curves](results/research/README.md) include the completed CNN study. GitHub Actions adds the cloud comparisons after the paired review and the extra second opinions without neighbor evidence. Run `python -m leafy.research` from the finished checkpoint to regenerate them.

After paired review, GitHub Actions publishes `results/comparison/README.md` with four charts and five CSV tables. Reproduce the report from the completed checkpoint with `python -m leafy.comparison`. It uses the saved evidence and validation-derived cutoffs without API access. See [the handoff](HANDOFF.md) for current progress and limitations.

### Dataset attribution

Yang, Qing, Shukai Duan, and Lidan Wang. "Efficient Identification of Apple
Leaf Diseases in the Wild Using Convolutional Neural Networks." Agronomy
12(11), 2784 (2022). [DOI](https://doi.org/10.3390/agronomy12112784).
AppleLeaf9 is licensed under CC BY 4.0. The subset's source manifest records
individual file provenance.
