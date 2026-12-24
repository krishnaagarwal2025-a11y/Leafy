"""Build self-contained Colab GPU notebooks for Leafy V2.

Produces:
- experiments/v2/expanded/Leafy_V2_GPU.ipynb  (Expanded AppleLeaf9 + 4 core baselines + B3 + ConvNeXt-Tiny + 9-class)
- experiments/v2/phase2/Leafy_GPU.ipynb     (Updated Phase 2 notebook with fixed adaptive segmentation)
"""

from __future__ import annotations

import base64
import json
import uuid
import zlib
from pathlib import Path

EXPANDED_OUT = Path("experiments/v2/expanded")
PHASE2_OUT = Path("experiments/v2/phase2")


def _cell(source: str, kind: str = "code", cid: str | None = None) -> dict:
    item = {
        "cell_type": kind,
        "metadata": {},
        "id": cid or str(uuid.uuid5(uuid.NAMESPACE_URL, source))[:8],
        "source": source.splitlines(True),
    }
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def build_expanded_notebook(
    manifest_6: Path = EXPANDED_OUT / "manifest_6class.csv",
    manifest_9: Path | None = EXPANDED_OUT / "manifest_9class.csv",
    out_path: Path = EXPANDED_OUT / "Leafy_V2_GPU.ipynb",
):
    if not manifest_6.exists():
        raise FileNotFoundError(f"Build expanded manifests first: {manifest_6}")

    cells = []
    cells.append(
        _cell(
            """# Leafy V2 · Expanded AppleLeaf9 GPU Training (Free Colab T4 / Kaggle T4×2 or P100)

**Runtime:** Free GPU only — **Colab** (`Runtime → Change runtime type → T4 GPU`) or **Kaggle** (`Settings → Accelerator: GPU T4 x2 / P100`, `Internet: On`). No API keys, no paid compute, and no Google Drive mount are required.

This notebook runs:
1. Hard CUDA check (refuses to silently fall back to CPU) + auto-detects Colab (`/content`) vs Kaggle (`/kaggle/working`).
2. Clones/pulls the default `main` branch (including the **fixed disease-aware leaf segmentation** that resolves the 91% vs 8% PlantVillage/AppleLeaf9 shortcut and 0% powdery mildew bug).
3. Verifies the pinned, deduplicated **6-class and 9-class AppleLeaf9 + PlantVillage manifests** by SHA-256 (zero overlap with frozen V1 90-val/90-test or the 1,821 screened Cornell Plant Pathology 2020 images).
4. Downloads AppleLeaf9 in **one single archive** (~15s) plus only the needed PlantVillage apple photos.
5. **Stage A (fast ~18–22 min):** unmasked `resnet18`, `efficientnet_b0`, `efficientnet_b3` (300px), `convnext_tiny` (224px), single-view + 4-view TTA evaluation on both frozen V1 (`n=90`) and expanded V2 (`n=812`) test sets.
6. **Stage B:** training-only CLIP ViT-B/32 + FAISS index (`5,411` train), upgraded consensus failure detector, selective re-evaluation metrics, training curves, and **untouched Cornell Plant Pathology 2020 external evaluation (1,559 images)** → saves `leafy-v2-core-results.zip` immediately.
7. **Stage C:** disk-cached adaptive-masked ablations (`resnet18`, `efficientnet_b0` + Cornell masked eval) and **9-class taxonomy expansion** (`convnext_tiny`, `efficientnet_b0`) → saves `leafy-v2-full-results.zip`.

**Tip:** Download `leafy-v2-core-results.zip` right after Stage B before starting Stage C!""",
            kind="markdown",
        )
    )

    cells.append(
        _cell(
            """import torch, sys, os, json, shutil, zipfile, subprocess
from pathlib import Path

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required! Enable free T4 GPU (Colab) or GPU T4 x2 / P100 (Kaggle) and rerun.")

IN_KAGGLE = Path("/kaggle/working").exists()
BASE = Path("/kaggle/working") if IN_KAGGLE else Path("/content")
PLATFORM = "Kaggle" if IN_KAGGLE else "Colab"
print(f"Platform: {PLATFORM} | Base dir: {BASE}")
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda, "| PyTorch:", torch.__version__)
print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

# Clone ONLY the default main branch at latest pushed commit (keeps repo tiny & exact).
work = BASE / "Leafy-V2"
if not work.exists():
    subprocess.run(
        ["git", "clone", "--branch", "main", "--single-branch",
         "https://github.com/krishnaagarwal2025-a11y/Leafy.git", str(work)],
        check=True,
    )
else:
    subprocess.run(["git", "-C", str(work), "pull", "--ff-only", "origin", "main"], check=True)
os.chdir(work)
if str(work) not in sys.path:
    sys.path.insert(0, str(work))
print("Repo HEAD:", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip())"""
        )
    )

    cells.append(
        _cell(
            """# Install minimal extra packages (Colab already has torch, torchvision, numpy, cv2, PIL, sklearn).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "transformers==4.57.6", "pyarrow"], check=True)
import cv2
cv2.setNumThreads(1)
print("Dependencies ready.")"""
        )
    )

    # Verify SHA-256 directly from cloned repo (no 1.8MB embedded base64 bloat -> loads fast in browser!).
    import hashlib

    m6_sha = hashlib.sha256(manifest_6.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    cells.append(
        _cell(
            f"""# Verify pinned 6-class expanded manifest from cloned repo (SHA-256 checked).
import hashlib
m6 = Path("experiments/v2/expanded/manifest_6class.csv")
assert m6.exists(), "manifest_6class.csv missing — check git clone!"
got_m6 = hashlib.sha256(m6.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest()
assert got_m6 == "{m6_sha}", f"Manifest SHA mismatch: {{got_m6}}"
print("Verified manifest_6class.csv:", got_m6[:12])"""
        )
    )

    if manifest_9 and manifest_9.exists():
        m9_sha = hashlib.sha256(manifest_9.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        cells.append(
            _cell(
                f"""# Verify pinned 9-class expanded manifest from cloned repo (SHA-256 checked).
m9 = Path("experiments/v2/expanded/manifest_9class.csv")
assert m9.exists(), "manifest_9class.csv missing — check git clone!"
got_m9 = hashlib.sha256(m9.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest()
assert got_m9 == "{m9_sha}", f"Manifest SHA mismatch: {{got_m9}}"
print("Verified manifest_9class.csv:", got_m9[:12])"""
            )
        )

    cells.append(
        _cell(
            """# Fast download: fetch AppleLeaf9 zip once + only the needed PlantVillage files.
from leafy.cornell import records
from leafy.download import REPOSITORY, REVISION, blob_hash
from leafy.v2.data import ROOT, collect

archive = ROOT / "archives/appleleaf9.zip"
archive.parent.mkdir(parents=True, exist_ok=True)
if not archive.exists():
    url = f"https://github.com/{REPOSITORY}/archive/{REVISION}.zip"
    subprocess.run(["curl", "-L", "--retry", "3", "-sS", "-o", str(archive), url], check=True)
print("AppleLeaf9 archive size MB:", round(archive.stat().st_size / 1e6, 1))

# Collect all unique rows referenced by 6-class (and 9-class if present).
rows_all = records(Path("experiments/v2/expanded/manifest_6class.csv"))
m9_path = Path("experiments/v2/expanded/manifest_9class.csv")
if m9_path.exists():
    rows_all = rows_all + records(m9_path)
unique = {r["path"]: r for r in rows_all}

# Extract AppleLeaf9 rows directly from zip (super fast!).
raw_root = ROOT / "raw"
by_source = {r["source_path"]: r for r in unique.values() if r.get("repo", REPOSITORY) == REPOSITORY}
extracted = 0
with zipfile.ZipFile(archive) as zf:
    prefix = zf.namelist()[0].split("/")[0] + "/"
    for info in zf.infolist():
        if info.is_dir():
            continue
        rel = info.filename[len(prefix):] if info.filename.startswith(prefix) else info.filename
        r = by_source.get(rel)
        if not r:
            continue
        dest = raw_root / r["path"]
        if not dest.exists():
            data = zf.read(info.filename)
            assert blob_hash(data) == r["blob_sha"], f"Blob mismatch: {rel}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            extracted += 1
print(f"Extracted {extracted} AppleLeaf9 images.")

# Download PlantVillage images listed in manifest.
pv_rows = [r for r in unique.values() if r.get("repo") != REPOSITORY]
missing_pv = [r for r in pv_rows if not (raw_root / r["path"]).exists()]
print(f"Downloading {len(missing_pv)} PlantVillage images...")
if missing_pv:
    collect(missing_pv)
print("All images ready!")"""
        )
    )

    cells.append(
        _cell(
            """# Verify the FIXED adaptive leaf segmentation across all classes & domains before training!
from leafy.v2.seg_audit import run_audit
seg_stats = run_audit(Path("experiments/v2/expanded/manifest_6class.csv"), Path("artifacts/v2/seg_audit"), sample_per_group=25)
print("Legacy domain gap (pp):", seg_stats["legacy"]["domain_gap_pp"], "-> Adaptive:", seg_stats["adaptive"]["domain_gap_pp"])
print("Legacy class gap  (pp):", seg_stats["legacy"]["class_gap_pp"], "-> Adaptive:", seg_stats["adaptive"]["class_gap_pp"])"""
        )
    )

    cells.append(
        _cell(
            """# STAGE A (FAST ~18 min on T4) — Core unmasked 6-class models + stronger backbones!
# Downloads immediately in the next cell before any slower GrabCut masked runs.
from argparse import Namespace
from leafy.v2.train import run as train_run

MANIFEST_6 = Path("experiments/v2/expanded/manifest_6class.csv")
OUT_ROOT = Path("artifacts/v2/expanded_runs")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

fast_runs = [
    ("resnet18", "original", 224, 15, 32, False, None, None),
    ("efficientnet_b0", "original", 224, 15, 32, False, None, None),
    ("efficientnet_b3", "original", 300, 12, 24, True, 5e-5, 5e-4),
    ("convnext_tiny", "original", 224, 12, 24, True, 5e-5, 5e-4),
]

for model, mode, size, epochs, batch, unfreeze, lr, hlr in fast_runs:
    dest = OUT_ROOT / f"6class_{model}_{mode}"
    if (dest / "complete.json").exists():
        print("Skipping completed:", dest)
        continue
    train_run(Namespace(
        model=model, manifest=MANIFEST_6, phase2=mode, size=size, batch=batch,
        epochs=epochs, patience=4, seed=42, lr=lr, head_lr=hlr,
        weight_decay=0.02 if unfreeze else 0.01, label_smoothing=0.05, scheduler="cosine",
        samples_per_class=None, rrc=True, unfreeze_all=unfreeze,
        require_gpu=True, no_amp=False, overwrite=False, tta=False,
        out_dir=dest, evaluate=False, predict=None,
    ))
    for use_tta in (False, True):
        train_run(Namespace(
            model=model, manifest=MANIFEST_6, phase2=mode, size=size, batch=batch,
            epochs=epochs, patience=4, seed=42, lr=lr, head_lr=hlr,
            weight_decay=0.02 if unfreeze else 0.01, label_smoothing=0.05, scheduler="cosine",
            samples_per_class=None, rrc=False, unfreeze_all=unfreeze,
            require_gpu=True, no_amp=False, overwrite=False, tta=use_tta,
            out_dir=dest, evaluate=True, predict=None,
        ))
    for jf in ("test.json", "test_tta.json", "test_v2.json", "test_v2_tta.json"):
        fp = dest / jf
        if fp.exists():
            m = json.loads(fp.read_text())
            scab = m.get("scab", {}).get("f1-score", 0.0)
            pm = m.get("powdery_mildew", {}).get("f1-score", 0.0)
            alt = m.get("alternaria_leaf_spot", {}).get("f1-score", 0.0)
            print(f"  [{dest.name}] {jf}: acc={m['accuracy']:.4f} f1={m['macro avg']['f1-score']:.4f} ece={m.get('ece',0):.4f} | scab={scab:.3f} pm={pm:.3f} alt={alt:.3f}", flush=True)
    (dest / "complete.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "model": model, "mode": mode}))
    shutil.make_archive(str(BASE / "leafy-v2-core-results"), "zip", str(OUT_ROOT))
    torch.cuda.empty_cache()
print("Fast 6-class core + strong backbones complete!")"""
        )
    )

    cells.append(
        _cell(
            """# STAGE B — Expanded CLIP/FAISS retrieval, upgraded consensus detector,
# training curves, AND untouched Cornell Plant Pathology 2020 external evaluation (1,559 images)!
from leafy.v2.research_v2 import build_clip_index, evaluate_pair_v2, generate_training_curves
from leafy.v2.eval_cornell_v2 import eval_models_on_cornell

RET_DIR = Path("artifacts/v2/retrieval_6class")
build_clip_index(MANIFEST_6, RET_DIR, batch_size=64)

run_dirs = {p.name: p for p in sorted(OUT_ROOT.glob("6class_*")) if (p / "history.csv").exists()}
generate_training_curves(run_dirs, OUT_ROOT / "training_curves_6class.png")

pair_a = OUT_ROOT / ("6class_convnext_tiny_original" if (OUT_ROOT / "6class_convnext_tiny_original/best.pt").exists() else "6class_resnet18_original")
pair_b = OUT_ROOT / ("6class_efficientnet_b3_original" if (OUT_ROOT / "6class_efficientnet_b3_original/best.pt").exists() else "6class_efficientnet_b0_original")
evaluate_pair_v2(pair_a, pair_b, RET_DIR, OUT_ROOT / "pair_eval")

# Run full untouched Cornell Plant Pathology 2020 external field evaluation (1,559 eligible images)!
eval_runs = [OUT_ROOT / n for n in ("6class_resnet18_original", "6class_efficientnet_b0_original", "6class_efficientnet_b3_original", "6class_convnext_tiny_original") if (OUT_ROOT / n / "best.pt").exists()]
eval_models_on_cornell(eval_runs, OUT_ROOT / "cornell_v2", retrieval_dir=RET_DIR, use_tta=True, batch_size=32)

# Save compact metadata + ZIP (exclude raw datasets & large .faiss binary) and download immediately!
shutil.copytree(RET_DIR, OUT_ROOT / "retrieval_meta", dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.faiss"))
core_zip = BASE / "leafy-v2-core-results.zip"
shutil.make_archive(str(core_zip.with_suffix("")), "zip", str(OUT_ROOT))
print(f"\\n=== CORE + CORNELL COMPLETE! Saved {core_zip} ({core_zip.stat().st_size / 1e6:.1f} MB) ===")
for d in sorted(OUT_ROOT.glob("6class_*")):
    for jf in ("test.json", "test_tta.json", "test_v2.json", "test_v2_tta.json"):
        fp = d / jf
        if fp.exists():
            m = json.loads(fp.read_text())
            print(f"{d.name:36s} {jf:16s} acc={m['accuracy']:.4f} f1={m['macro avg']['f1-score']:.4f} ece={m.get('ece',0):.4f}")"""
        )
    )

    cells.append(
        _cell(
            """# DOWNLOAD CHECKPOINT 1 IMMEDIATELY (before running masked or 9-class models)!
core_zip = BASE / "leafy-v2-core-results.zip"
if "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(core_zip))
else:
    print(f"Saved {core_zip} — download it from the Kaggle Output tab now!")"""
        )
    )

    cells.append(
        _cell(
            """# STAGE C (Optional same/second session) — Cached Adaptive-Masked Ablation & 9-Class Expansion!
# Masks are cached ONCE to data/v2/masked_cache/ so subsequent masked models load in seconds.
MANIFEST_9 = Path("experiments/v2/expanded/manifest_9class.csv")
extra_runs = [
    (MANIFEST_6, "6class", "resnet18", "masked", 224, 15, 32, False, None, None),
    (MANIFEST_6, "6class", "efficientnet_b0", "masked", 224, 15, 32, False, None, None),
    (MANIFEST_9, "9class", "convnext_tiny", "original", 224, 12, 24, True, 5e-5, 5e-4),
    (MANIFEST_9, "9class", "efficientnet_b0", "original", 224, 12, 32, False, None, None),
]
for mf, tag, model, mode, size, epochs, batch, unfreeze, lr, hlr in extra_runs:
    if not mf.exists():
        continue
    dest = OUT_ROOT / f"{tag}_{model}_{mode}"
    if (dest / "complete.json").exists():
        continue
    train_run(Namespace(
        model=model, manifest=mf, phase2=mode, size=size, batch=batch,
        epochs=epochs, patience=4, seed=42, lr=lr, head_lr=hlr,
        weight_decay=0.02 if unfreeze else 0.01, label_smoothing=0.05, scheduler="cosine",
        samples_per_class=None, rrc=True, unfreeze_all=unfreeze,
        require_gpu=True, no_amp=False, overwrite=False, tta=False,
        out_dir=dest, evaluate=False, predict=None,
    ))
    for use_tta in (False, True):
        train_run(Namespace(
            model=model, manifest=mf, phase2=mode, size=size, batch=batch,
            epochs=epochs, patience=4, seed=42, lr=lr, head_lr=hlr,
            weight_decay=0.02 if unfreeze else 0.01, label_smoothing=0.05, scheduler="cosine",
            samples_per_class=None, rrc=False, unfreeze_all=unfreeze,
            require_gpu=True, no_amp=False, overwrite=False, tta=use_tta,
            out_dir=dest, evaluate=True, predict=None,
        ))
    for jf in ("test.json", "test_tta.json", "test_v2.json", "test_v2_tta.json"):
        fp = dest / jf
        if fp.exists():
            m = json.loads(fp.read_text())
            print(f"  [{dest.name}] {jf}: acc={m['accuracy']:.4f} f1={m['macro avg']['f1-score']:.4f} ece={m.get('ece',0):.4f}", flush=True)
    (dest / "complete.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "model": model, "mode": mode}))
    shutil.make_archive(str(BASE / "leafy-v2-full-results"), "zip", str(OUT_ROOT))
    torch.cuda.empty_cache()

# Evaluate masked 6-class models on untouched Cornell 2020 (1,559 images) too!
masked_cornell = [OUT_ROOT / n for n in ("6class_resnet18_masked", "6class_efficientnet_b0_masked") if (OUT_ROOT / n / "best.pt").exists()]
if masked_cornell:
    from leafy.v2.eval_cornell_v2 import eval_models_on_cornell
    eval_models_on_cornell(masked_cornell, OUT_ROOT / "cornell_v2_masked", retrieval_dir=RET_DIR, use_tta=True, batch_size=32)
    shutil.make_archive(str(BASE / "leafy-v2-full-results"), "zip", str(OUT_ROOT))
print(f"All masked ablations, Cornell masked eval & 9-class models complete! Archive: {BASE / 'leafy-v2-full-results.zip'}")"""
        )
    )

    cells.append(
        _cell(
            """# Download complete results & best checkpoints!
full_zip = BASE / "leafy-v2-full-results.zip"
if "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(full_zip))
else:
    print(f"Saved {full_zip} — download it from the Kaggle Output tab!")"""
        )
    )

    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Built {out_path} ({len(cells)} cells)")


def build_phase2_notebook():
    """Keep Phase 2 notebook working cleanly with the updated segment.py & train.py."""
    cells = []
    cells.append(
        _cell(
            """# Leafy V2 · Phase 2 (Balanced Training + Fixed Segmentation)
Use a free T4 GPU runtime. No Drive mount, credentials or paid resources are required.
Download the final ZIP before the session ends. Test evaluation stays separate.""",
            "markdown",
        )
    )
    cells.append(
        _cell(
            """import torch, os, tempfile, json, sys, base64, zlib
from pathlib import Path
if not torch.cuda.is_available():
    raise RuntimeError("Choose a free GPU runtime before running this notebook.")
print(torch.cuda.get_device_name(0), torch.__version__)
work = Path(tempfile.mkdtemp(prefix='leafy-'))
os.chdir(work)
sys.path.insert(0, str(work))
Path('leafy/v2').mkdir(parents=True, exist_ok=True)
print(work)"""
        )
    )
    files = [
        "__init__", "download", "cornell", "consensus", "reevaluate", "trust",
        "v2/__init__", "v2/data", "v2/quality", "v2/segment", "v2/train",
    ]
    for stem in files:
        path = Path("leafy") / (stem + ".py")
        src = path.read_text(encoding="utf-8")
        cells.append(_cell(f"%%writefile {path.as_posix()}\n" + src))
    encoded = base64.b64encode(zlib.compress((PHASE2_OUT / "manifest.csv").read_bytes(), 9)).decode()
    cells.append(
        _cell(
            """manifest = Path("experiments/v2/phase2/manifest.csv")
manifest.parent.mkdir(parents=True, exist_ok=True)
manifest.write_bytes(zlib.decompress(base64.b64decode("""
            + repr(encoded)
            + """)))
from leafy.v2.train import phase2_rows, run
from leafy.v2.data import collect
rows, digest = phase2_rows()
collect([r for r in rows if r["split"] != "test"])"""
        )
    )
    cells.append(
        _cell(
            """from argparse import Namespace
import shutil, cv2
cv2.setNumThreads(1)
for model in ("resnet18", "efficientnet_b0"):
    for mode in ("masked", "original"):
        dest = Path("artifacts/v2") / digest[:12] / model / mode
        if (dest / "complete.json").exists():
            continue
        run(Namespace(
            model=model, manifest=None, phase2=mode, batch=32, size=224, epochs=10,
            patience=4, seed=42, lr=None, head_lr=None, weight_decay=0.01,
            label_smoothing=0.05, scheduler="cosine", samples_per_class=None,
            rrc=True, unfreeze_all=False, require_gpu=True, no_amp=False,
            overwrite=False, tta=False, out_dir=None, evaluate=False, predict=None,
        ))
        (dest / "complete.json").write_text(json.dumps({
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "manifest": digest, "model": model, "mode": mode,
        }))
        shutil.make_archive("leafy-v2-results", "zip", "artifacts/v2")
        torch.cuda.empty_cache()
print("Validation complete. Download leafy-v2-results.zip from Files.")"""
        )
    )
    cells.append(_cell("""from google.colab import files\nfiles.download("leafy-v2-results.zip")"""))
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (PHASE2_OUT / "Leafy_GPU.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Updated {PHASE2_OUT / 'Leafy_GPU.ipynb'} ({len(cells)} cells)")


if __name__ == "__main__":
    build_phase2_notebook()
    if (EXPANDED_OUT / "manifest_6class.csv").exists():
        build_expanded_notebook()
