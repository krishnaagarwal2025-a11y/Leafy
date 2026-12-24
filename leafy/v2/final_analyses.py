"""Offline Leafy V2 deepening analyses (strictly zero test/Cornell/OOD tuning).

Produces:
1. Non-leaf / OOD rejection evaluation (`ood_eval.json`, `ood_eval.png`):
   - Evaluates validation-calibrated CLIP top-1 similarity, MSP, and free-energy
     thresholds (`experiments/v2/expanded/final_artifacts/ood_calibration.json`)
     against in-distribution `test_v2` (n=812) vs reproducible non-leaf images
     (diverse synthetic textures/patterns + public benchmark photos with SHA-256).
2. Temperature-calibrated selective re-evaluation & matched-coverage analysis
   (`calibrated_selective_analysis.json`, `calibrated_selective_comparison.png`):
   - Compares raw (T=1.0) vs validation-fitted T-scaled logits fed into
     `detect_consensus_v2` across `val_v2`, `test_v1`, and `test_v2`.
   - Computes exact matched V1 coverage (85.12%, n=1,327) on Cornell 2020 for
     both V2 pairs (`orig` and `masked`), including `scab` accepted accuracy,
     shared-3 macro-F1, `scab -> rust` / `scab -> healthy` error counts, and
     direct verified comparison to V1 (`results/cornell/decisions.csv`).
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from leafy import LABELS
from leafy.cornell import SHARED, records
from leafy.v2.quality import check_ood, softmax_np
from leafy.v2.research_v2 import detect_consensus_v2, trust_profile_generic
from leafy.v2.segment import FILL

RUNS_ROOT = Path("artifacts/v2/expanded_runs")
ARTIFACTS_DIR = Path("experiments/v2/expanded/final_artifacts")
OOD_CACHE = Path("artifacts/v2/ood_cache")

# Classic public computer-vision non-leaf benchmark photographs (downloaded to gitignored cache).
PUBLIC_NON_LEAF_URLS: list[tuple[str, str]] = [
    ("dog_pytorch", "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"),
    ("bus_ultralytics", "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg"),
    ("zidane_ultralytics", "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg"),
    ("coco_cats", "http://images.cocodataset.org/val2017/000000039769.jpg"),
    ("coco_zebra", "http://images.cocodataset.org/val2017/000000000285.jpg"),
    ("coco_kitchen", "http://images.cocodataset.org/val2017/000000000139.jpg"),
    ("coco_street", "http://images.cocodataset.org/val2017/000000000632.jpg"),
    ("coco_plane", "http://images.cocodataset.org/val2017/000000000724.jpg"),
    ("coco_pizza", "http://images.cocodataset.org/val2017/000000000802.jpg"),
    ("coco_teddy", "http://images.cocodataset.org/val2017/000000000872.jpg"),
    ("coco_clock", "http://images.cocodataset.org/val2017/000000001000.jpg"),
    ("coco_train", "http://images.cocodataset.org/val2017/000000001268.jpg"),
]


def free_energy(logits: np.ndarray) -> np.ndarray:
    """Compute Helmholtz free energy -logsumexp(z) per sample (higher = more OOD)."""
    z = np.asarray(logits, dtype=np.float64)
    m = z.max(axis=-1, keepdims=True)
    return -(m[..., 0] + np.log(np.exp(z - m).sum(axis=-1)))


def compute_ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    """Compute AUROC and FPR@95%TPR where higher scores denote more OOD."""
    from sklearn.metrics import roc_auc_score, roc_curve

    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)
    y = np.concatenate([np.zeros(len(id_s), dtype=np.int64), np.ones(len(ood_s), dtype=np.int64)])
    s = np.concatenate([id_s, ood_s])
    auroc = float(roc_auc_score(y, s))
    fpr, tpr, ths = roc_curve(y, s)
    idx = np.where(tpr >= 0.95)[0]
    fpr95 = float(fpr[idx[0]]) if len(idx) else 1.0
    th95 = float(ths[idx[0]]) if len(idx) else float("nan")
    return {
        "auroc": round(auroc, 5),
        "fpr_at_95_tpr": round(fpr95, 5),
        "threshold_at_95_tpr": round(th95, 5) if math.isfinite(th95) else None,
        "id_mean": round(float(id_s.mean()), 4),
        "id_std": round(float(id_s.std()), 4),
        "ood_mean": round(float(ood_s.mean()), 4),
        "ood_std": round(float(ood_s.std()), 4),
    }


def generate_synthetic_ood_images(size: int = 224, seed: int = 42) -> list[tuple[str, str, Image.Image]]:
    """Build 48 deterministic non-leaf synthetic images across 6 distinct categories."""
    rng = np.random.default_rng(seed)
    items: list[tuple[str, str, Image.Image]] = []

    # 1. Solid colors (8)
    solids = [
        ("white", (255, 255, 255)),
        ("black", (0, 0, 0)),
        ("red", (220, 30, 30)),
        ("blue", (25, 80, 220)),
        ("magenta", (210, 40, 200)),
        ("yellow", (245, 225, 40)),
        ("gray", (128, 128, 128)),
        ("pure_green", (35, 190, 45)),
    ]
    for name, rgb in solids:
        items.append((f"solid_{name}", "synthetic_solid", Image.new("RGB", (size, size), rgb)))

    # 2. Gradients (8)
    xx, yy = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    for i in range(8):
        c1 = rng.integers(0, 256, size=3).astype(np.float32)
        c2 = rng.integers(0, 256, size=3).astype(np.float32)
        if i % 3 == 0:
            t = xx
        elif i % 3 == 1:
            t = yy
        else:
            t = np.clip(np.hypot(xx - 0.5, yy - 0.5) * 1.45, 0, 1)
        arr = (c1 * (1 - t[..., None]) + c2 * t[..., None]).clip(0, 255).astype(np.uint8)
        items.append((f"gradient_{i}", "synthetic_gradient", Image.fromarray(arr)))

    # 3. Geometric patterns (8)
    for i in range(8):
        im = Image.new("RGB", (size, size), tuple(int(v) for v in rng.integers(200, 255, size=3)))
        dr = ImageDraw.Draw(im)
        if i == 0:  # checkerboard
            step = 28
            for r in range(0, size, step):
                for c in range(0, size, step):
                    if ((r // step) + (c // step)) % 2 == 0:
                        dr.rectangle([c, r, c + step, r + step], fill=(15, 15, 15))
        elif i == 1:  # horizontal stripes
            for r in range(0, size, 16):
                dr.rectangle([0, r, size, r + 7], fill=(20, 60, 180))
        elif i == 2:  # vertical stripes
            for c in range(0, size, 18):
                dr.rectangle([c, 0, c + 8, size], fill=(200, 40, 40))
        elif i == 3:  # concentric circles
            for rad in range(size // 2, 10, -14):
                col = (30, 30, 30) if (rad // 14) % 2 == 0 else (240, 180, 30)
                dr.ellipse([size // 2 - rad, size // 2 - rad, size // 2 + rad, size // 2 + rad], fill=col)
        else:
            for _ in range(10):
                x0, y0 = int(rng.integers(0, size - 20)), int(rng.integers(0, size - 20))
                x1, y1 = int(rng.integers(x0 + 10, size)), int(rng.integers(y0 + 10, size))
                col = tuple(int(v) for v in rng.integers(0, 255, size=3))
                if i % 2 == 0:
                    dr.rectangle([x0, y0, x1, y1], fill=col, outline=(0, 0, 0), width=2)
                else:
                    dr.ellipse([x0, y0, x1, y1], fill=col, outline=(255, 255, 255), width=2)
        items.append((f"geom_{i}", "synthetic_geometric", im))

    # 4. Random noise (8)
    for i in range(8):
        if i < 3:
            arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        elif i < 6:
            mu = float(rng.integers(60, 195))
            arr = rng.normal(mu, 45.0, size=(size, size, 3)).clip(0, 255).astype(np.uint8)
        else:
            # salt & pepper
            u = rng.random((size, size))
            arr = np.full((size, size, 3), 128, dtype=np.uint8)
            arr[u < 0.25] = 0
            arr[u > 0.75] = 255
        items.append((f"noise_{i}", "synthetic_noise", Image.fromarray(arr)))

    # 5. Procedural textures (8)
    for i in range(8):
        if i < 2:  # sinusoidal ripples
            f1, f2 = 6 + i * 5, 4 + i * 3
            val = (np.sin(xx * f1 * math.pi + np.cos(yy * f2 * math.pi)) * 0.5 + 0.5) * 255
            arr = np.stack([val * 0.7, val * 0.55, val * 0.4], axis=-1).clip(0, 255).astype(np.uint8)
            im = Image.fromarray(arr)
        elif i < 4:  # brick wall
            im = Image.new("RGB", (size, size), (195, 190, 180))
            dr = ImageDraw.Draw(im)
            bh, bw = 28, 56
            for row_i, y0 in enumerate(range(0, size, bh)):
                off = (bw // 2) if row_i % 2 else 0
                for x0 in range(-bw, size, bw):
                    col = (155 + int(rng.integers(-20, 20)), 75 + int(rng.integers(-15, 15)), 55 + int(rng.integers(-10, 10)))
                    dr.rectangle([x0 + off + 2, y0 + 2, x0 + off + bw - 2, y0 + bh - 2], fill=col)
        elif i < 6:  # polka dots
            im = Image.new("RGB", (size, size), (25, 45, 95))
            dr = ImageDraw.Draw(im)
            for y0 in range(14, size, 28):
                for x0 in range(14, size, 28):
                    dr.ellipse([x0 - 8, y0 - 8, x0 + 8, y0 + 8], fill=(245, 220, 70))
        else:  # concrete-like multi-scale blocks
            base = rng.normal(140, 18, size=(size // 4, size // 4, 1)).repeat(4, axis=0).repeat(4, axis=1)
            fine = rng.normal(0, 12, size=(size, size, 3))
            arr = (base + fine).clip(0, 255).astype(np.uint8)
            im = Image.fromarray(arr)
        items.append((f"texture_{i}", "synthetic_texture", im))

    # 6. UI / chart mockups (8)
    for i in range(8):
        bg = (250, 250, 252) if i % 2 == 0 else (28, 32, 40)
        fg = (30, 40, 55) if i % 2 == 0 else (220, 228, 240)
        im = Image.new("RGB", (size, size), bg)
        dr = ImageDraw.Draw(im)
        dr.line([(28, 24), (28, size - 28), (size - 16, size - 28)], fill=fg, width=2)
        if i < 4:  # bar chart
            for b in range(6):
                bx = 40 + b * 28
                bh = int(rng.integers(30, size - 70))
                col = tuple(int(v) for v in rng.integers(50, 210, size=3))
                dr.rectangle([bx, size - 28 - bh, bx + 18, size - 28], fill=col)
        else:  # line chart + grid
            for g in range(40, size - 28, 30):
                dr.line([(28, g), (size - 16, g)], fill=(120, 130, 145), width=1)
            pts = [(32 + k * 25, int(rng.integers(35, size - 40))) for k in range(8)]
            dr.line(pts, fill=(45, 160, 220), width=3)
        items.append((f"chart_{i}", "synthetic_chart", im))

    return items


def fetch_public_non_leaf_images(cache_dir: Path = OOD_CACHE) -> list[tuple[str, str, str, Image.Image]]:
    """Download public CV benchmark photos into gitignored cache and return (name, group, sha256, img)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    loaded: list[tuple[str, str, str, Image.Image]] = []
    for name, url in PUBLIC_NON_LEAF_URLS:
        ext = ".png" if url.endswith(".png") else ".jpg"
        fp = cache_dir / f"{name}{ext}"
        try:
            if not fp.exists():
                req = urllib.request.Request(url, headers={"User-Agent": "leafy-v2-ood-eval/1.0"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    data = r.read()
                fp.write_bytes(data)
            else:
                data = fp.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            with Image.open(fp) as im:
                rgb = im.convert("RGB").copy()
            loaded.append((name, "public_non_leaf", sha, rgb))
        except Exception as exc:
            print(f"[OOD] Skipping {name} ({url}): {exc}", flush=True)
    return loaded


def run_ood_evaluation(
    runs_root: Path = RUNS_ROOT,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict:
    """Evaluate validation-calibrated OOD detectors on test_v2 (ID) vs non-leaf OOD images."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from sklearn.metrics import roc_curve
    from torchvision import transforms as T
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    from leafy.retrieval import MODEL as CLIP_MODEL, REVISION as CLIP_REV
    from leafy.v2.segment import FILL
    from leafy.v2.train import build_backbone

    ood_cal = json.loads((artifacts_dir / "ood_calibration.json").read_text(encoding="utf-8"))
    nh_all = json.loads((runs_root / "retrieval_meta/neighbors.json").read_text(encoding="utf-8"))
    id_sims = np.array(
        [r["neighbors"][0]["similarity"] for r in nh_all if r.get("split_v2") == "test"],
        dtype=np.float64,
    )
    assert len(id_sims) == 812, f"Expected 812 test_v2 queries, got {len(id_sims)}"

    # Gather OOD images (synthetic + public real non-leaf).
    synth = generate_synthetic_ood_images(size=224, seed=42)
    public = fetch_public_non_leaf_images()
    ood_records = []
    ood_images: list[Image.Image] = []
    for name, group, im in synth:
        raw = im.tobytes()
        ood_records.append({"name": name, "group": group, "sha256": hashlib.sha256(raw).hexdigest()})
        ood_images.append(im)
    for name, group, sha, im in public:
        ood_records.append({"name": name, "group": group, "sha256": sha})
        ood_images.append(im)

    groups = np.array([r["group"] for r in ood_records])
    print(f"OOD eval set: {len(ood_images)} total ({Counter(groups)})", flush=True)

    # 1. CLIP ViT-B/32 cosine similarity to V2 5,411 training embeddings.
    tr_vecs = np.load(runs_root / "retrieval_meta/clip_train.npy", allow_pickle=False).astype(np.float32)
    local_clip = Path("artifacts/clip")
    clip_src = local_clip if (local_clip / "pytorch_model.bin").exists() else CLIP_MODEL
    processor = CLIPImageProcessor.from_pretrained(clip_src, revision=CLIP_REV)
    clip_model = CLIPVisionModelWithProjection.from_pretrained(clip_src, revision=CLIP_REV).eval()
    ood_clip_batches = []
    with torch.inference_mode():
        for i in range(0, len(ood_images), 16):
            batch = ood_images[i : i + 16]
            px = processor(images=batch, return_tensors="pt").pixel_values
            em = clip_model(pixel_values=px).image_embeds.float().numpy()
            norms = np.linalg.norm(em, axis=1, keepdims=True)
            ood_clip_batches.append(em / np.maximum(norms, 1e-12))
    ood_clip_vecs = np.concatenate(ood_clip_batches, axis=0)
    ood_sims = (ood_clip_vecs @ tr_vecs.T).max(axis=1).astype(np.float64)
    del clip_model

    # 2. Primary V2 model logits (`6class_convnext_tiny_original` + `6class_efficientnet_b3_original`).
    model_names = ["6class_convnext_tiny_original", "6class_efficientnet_b3_original"]
    norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    from PIL import ImageOps

    per_model_results = {}
    plot_curves = {}

    for mname in model_names:
        rd = runs_root / mname
        id_npz = np.load(rd / "test_v2_tta_logits.npz", allow_pickle=False)
        id_logits = id_npz["logits"].astype(np.float64)
        id_msp = softmax_np(id_logits, 1.0).max(axis=1)
        id_eng = free_energy(id_logits)

        ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=True)
        cfg = ck["config"]
        sz = int(cfg.get("size", 224))
        net, _, _, _ = build_backbone(cfg["model"], len(cfg["labels"]), pretrained=False)
        net.load_state_dict(ck["model"])
        net.eval()

        xs = [norm(ImageOps.pad(im, (sz, sz), color=FILL)) for im in ood_images]
        ood_lg_chunks = []
        with torch.inference_mode():
            for i in range(0, len(xs), 16):
                ood_lg_chunks.append(net(torch.stack(xs[i : i + 16])).float().numpy())
        ood_logits = np.concatenate(ood_lg_chunks, axis=0).astype(np.float64)
        ood_msp = softmax_np(ood_logits, 1.0).max(axis=1)
        ood_eng = free_energy(ood_logits)
        del net

        th = ood_cal["by_model"][mname]
        # Validation-calibrated threshold checks (strictly zero tuning on test/OOD!).
        id_clip_rej = id_sims < th["clip_sim_threshold"]
        ood_clip_rej = ood_sims < th["clip_sim_threshold"]
        id_msp_rej = id_msp < th["msp_threshold"]
        ood_msp_rej = ood_msp < th["msp_threshold"]
        id_eng_rej = id_eng > th["energy_threshold"]
        ood_eng_rej = ood_eng > th["energy_threshold"]
        id_comb_rej = id_clip_rej | id_msp_rej | id_eng_rej
        ood_comb_rej = ood_clip_rej | ood_msp_rej | ood_eng_rej
        id_logit_rej = id_msp_rej | id_eng_rej
        ood_logit_rej = ood_msp_rej | ood_eng_rej

        # Also check realistic demo fallback threshold (0.62) for transparency.
        ood_clip_062 = ood_sims < 0.62
        id_clip_062 = id_sims < 0.62

        pub_mask = groups == "public_non_leaf"
        syn_mask = ~pub_mask

        def _rate(arr, mask=None):
            sub = arr if mask is None else arr[mask]
            return round(float(sub.mean()), 5) if len(sub) else None

        m_res = {
            "thresholds_val_p02": th,
            "clip_top1_sim": compute_ood_metrics(-id_sims, -ood_sims),
            "msp_raw": compute_ood_metrics(-id_msp, -ood_msp),
            "free_energy": compute_ood_metrics(id_eng, ood_eng),
            "rejection_rates_val_p02": {
                "clip_only": {
                    "id_false_reject": _rate(id_clip_rej),
                    "ood_detect_all": _rate(ood_clip_rej),
                    "ood_detect_synthetic": _rate(ood_clip_rej, syn_mask),
                    "ood_detect_public_photo": _rate(ood_clip_rej, pub_mask),
                },
                "msp_only": {
                    "id_false_reject": _rate(id_msp_rej),
                    "ood_detect_all": _rate(ood_msp_rej),
                    "ood_detect_synthetic": _rate(ood_msp_rej, syn_mask),
                    "ood_detect_public_photo": _rate(ood_msp_rej, pub_mask),
                },
                "energy_only": {
                    "id_false_reject": _rate(id_eng_rej),
                    "ood_detect_all": _rate(ood_eng_rej),
                    "ood_detect_synthetic": _rate(ood_eng_rej, syn_mask),
                    "ood_detect_public_photo": _rate(ood_eng_rej, pub_mask),
                },
                "logit_msp_or_energy": {
                    "id_false_reject": _rate(id_logit_rej),
                    "ood_detect_all": _rate(ood_logit_rej),
                    "ood_detect_synthetic": _rate(ood_logit_rej, syn_mask),
                    "ood_detect_public_photo": _rate(ood_logit_rej, pub_mask),
                },
                "combined_clip_msp_energy": {
                    "id_false_reject": _rate(id_comb_rej),
                    "ood_detect_all": _rate(ood_comb_rej),
                    "ood_detect_synthetic": _rate(ood_comb_rej, syn_mask),
                    "ood_detect_public_photo": _rate(ood_comb_rej, pub_mask),
                },
                "clip_fallback_062_ref": {
                    "id_false_reject": _rate(id_clip_062),
                    "ood_detect_all": _rate(ood_clip_062),
                    "ood_detect_synthetic": _rate(ood_clip_062, syn_mask),
                    "ood_detect_public_photo": _rate(ood_clip_062, pub_mask),
                },
            },
        }
        if pub_mask.any():
            m_res["public_photos_only"] = {
                "n": int(pub_mask.sum()),
                "clip_top1_sim": compute_ood_metrics(-id_sims, -ood_sims[pub_mask]),
                "msp_raw": compute_ood_metrics(-id_msp, -ood_msp[pub_mask]),
                "free_energy": compute_ood_metrics(id_eng, ood_eng[pub_mask]),
            }
        per_model_results[mname] = m_res
        if mname == "6class_convnext_tiny_original":
            plot_curves = {
                "id_sims": id_sims,
                "ood_sims": ood_sims,
                "id_msp": id_msp,
                "ood_msp": ood_msp,
                "id_eng": id_eng,
                "ood_eng": ood_eng,
                "pub_mask": pub_mask,
                "th": th,
            }

    # Plot ROC + score histograms for primary `6class_convnext_tiny_original`.
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    id_s, ood_s = plot_curves["id_sims"], plot_curves["ood_sims"]
    id_m, ood_m = plot_curves["id_msp"], plot_curves["ood_msp"]
    id_e, ood_e = plot_curves["id_eng"], plot_curves["ood_eng"]
    pub_mask = plot_curves["pub_mask"]
    th = plot_curves["th"]
    res_p = per_model_results["6class_convnext_tiny_original"]

    # Panel A: ROC curves
    ax = axes[0, 0]
    y_all = np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))])
    for label, s_id, s_ood, col, met in [
        ("CLIP top-1 sim", -id_s, -ood_s, "#176345", res_p["clip_top1_sim"]["auroc"]),
        ("ConvNeXt MSP", -id_m, -ood_m, "#2b6cb0", res_p["msp_raw"]["auroc"]),
        ("ConvNeXt free energy", id_e, ood_e, "#c05621", res_p["free_energy"]["auroc"]),
    ]:
        fpr, tpr, _ = roc_curve(y_all, np.concatenate([s_id, s_ood]))
        ax.plot(fpr, tpr, lw=2.0, color=col, label=f"{label} (AUROC={met:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#888", lw=1)
    ax.set_xlabel("False Positive Rate (ID test_v2)")
    ax.set_ylabel("True Positive Rate (Non-leaf OOD)")
    ax.set_title("OOD Detection ROC (n=812 ID vs n={} OOD)".format(len(ood_s)), fontweight="bold", fontsize=10)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    ax.grid(alpha=0.25)

    # Panel B: CLIP top-1 cosine similarity histogram
    ax = axes[0, 1]
    ax.hist(id_s, bins=25, density=True, alpha=0.65, color="#2e8b65", label="ID test_v2 (n=812)")
    ax.hist(ood_s[~pub_mask], bins=20, density=True, alpha=0.6, color="#c0392b", label=f"Synthetic OOD (n={int((~pub_mask).sum())})")
    if pub_mask.any():
        ax.hist(ood_s[pub_mask], bins=10, density=True, alpha=0.65, color="#805ad5", label=f"Public photos OOD (n={int(pub_mask.sum())})")
    ax.axvline(th["clip_sim_threshold"], color="#111", ls="--", lw=1.6, label=f"Val p02 cutoff ({th['clip_sim_threshold']:.3f})")
    ax.set_xlabel("Top-1 CLIP Cosine Similarity to V2 Train")
    ax.set_ylabel("Density")
    ax.set_title("CLIP Retrieval Similarity Separation", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, frameon=False)
    ax.grid(alpha=0.25)

    # Panel C: MSP histogram
    ax = axes[1, 0]
    ax.hist(id_m, bins=25, density=True, alpha=0.65, color="#2b6cb0", label="ID test_v2 (n=812)")
    ax.hist(ood_m, bins=20, density=True, alpha=0.6, color="#c0392b", label=f"Non-leaf OOD (n={len(ood_m)})")
    ax.axvline(th["msp_threshold"], color="#111", ls="--", lw=1.6, label=f"Val p02 cutoff ({th['msp_threshold']:.3f})")
    ax.set_xlabel("Max Softmax Probability (Raw, T=1.0)")
    ax.set_ylabel("Density")
    ax.set_title("ConvNeXt-Tiny MSP Separation", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    # Panel D: Free Energy histogram
    ax = axes[1, 1]
    ax.hist(id_e, bins=25, density=True, alpha=0.65, color="#2f855a", label="ID test_v2 (n=812)")
    ax.hist(ood_e, bins=20, density=True, alpha=0.6, color="#c05621", label=f"Non-leaf OOD (n={len(ood_e)})")
    ax.axvline(th["energy_threshold"], color="#111", ls="--", lw=1.6, label=f"Val p98 cutoff ({th['energy_threshold']:.2f})")
    ax.set_xlabel("Free Energy = -logsumexp(logits) (higher = OOD)")
    ax.set_ylabel("Density")
    ax.set_title("ConvNeXt-Tiny Free-Energy Separation", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(artifacts_dir / "ood_eval.png", dpi=150)
    plt.close(fig)

    out = {
        "in_distribution": {"split": "test_v2", "n": int(len(id_sims))},
        "ood_set": {
            "total_n": int(len(ood_records)),
            "counts_by_group": dict(Counter(groups)),
            "public_photo_checksums": [
                {"name": r["name"], "sha256": r["sha256"]}
                for r in ood_records
                if r["group"] == "public_non_leaf"
            ],
            "note": "Thresholds strictly from validation (ood_calibration.json, 2% quantile). Zero tuning on test or OOD.",
        },
        "models": per_model_results,
    }
    (artifacts_dir / "ood_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved ood_eval.json and ood_eval.png", flush=True)
    return out


def compute_matched_coverage_metrics(
    rows: list[dict],
    target_n: int,
    *,
    pred_col: str = "pred_a",
    final_col: str = "final",
    action_col: str = "action",
    risk_col: str = "risk_score",
    id_col: str = "image_id",
) -> dict:
    """Rank by ascending risk score and evaluate top `target_n` accepted images."""
    from sklearn.metrics import accuracy_score, f1_score

    ranked = sorted(rows, key=lambda r: (float(r[risk_col]), r[id_col]))
    accepted = ranked[:target_n]
    y_acc = [r["true_label"] for r in accepted]
    p_init = [r[pred_col] for r in accepted]
    # Apply the controller's actual revise action if present; deferred-turned-accepted fall back to initial.
    p_fin = [
        r[final_col] if (r[action_col] == "revise" and r[final_col]) else r[pred_col]
        for r in accepted
    ]
    rev_in_acc = [r for r in accepted if r[action_col] == "revise" and r[final_col]]
    fixed = sum(r[final_col] == r["true_label"] and r[pred_col] != r["true_label"] for r in rev_in_acc)
    lost = sum(r[pred_col] == r["true_label"] and r[final_col] != r["true_label"] for r in rev_in_acc)

    scab_idx = [i for i, y in enumerate(y_acc) if y == "scab"]
    scab_init_acc = sum(p_init[i] == "scab" for i in scab_idx) / max(1, len(scab_idx))
    scab_fin_acc = sum(p_fin[i] == "scab" for i in scab_idx) / max(1, len(scab_idx))
    scab_preds_fin = Counter(p_fin[i] for i in scab_idx)

    return {
        "total": len(rows),
        "accepted": len(accepted),
        "coverage": round(len(accepted) / max(1, len(rows)), 5),
        "cutoff_risk_at_k": round(float(accepted[-1][risk_col]), 5) if accepted else None,
        "initial_acc_on_accepted": round(accuracy_score(y_acc, p_init), 5),
        "final_acc_on_accepted": round(accuracy_score(y_acc, p_fin), 5),
        "initial_macro_f1_shared3": round(f1_score(y_acc, p_init, labels=list(SHARED), average="macro", zero_division=0), 5),
        "final_macro_f1_shared3": round(f1_score(y_acc, p_fin, labels=list(SHARED), average="macro", zero_division=0), 5),
        "revised_in_accepted": len(rev_in_acc),
        "errors_fixed": int(fixed),
        "correct_lost": int(lost),
        "scab_accepted_n": len(scab_idx),
        "scab_initial_acc": round(scab_init_acc, 5),
        "scab_final_acc": round(scab_fin_acc, 5),
        "scab_error_breakdown_final": {
            "correct_scab": int(scab_preds_fin.get("scab", 0)),
            "scab_to_rust": int(scab_preds_fin.get("rust", 0)),
            "scab_to_healthy": int(scab_preds_fin.get("healthy", 0)),
            "scab_to_other": int(
                sum(v for k, v in scab_preds_fin.items() if k not in ("scab", "rust", "healthy"))
            ),
        },
    }


def _aurc(risks: np.ndarray, correct: np.ndarray) -> float:
    order = np.argsort(risks)
    err = 1.0 - correct[order].astype(np.float64)
    n = len(err)
    cov = np.arange(1, n + 1) / n
    rsk = np.cumsum(err) / np.arange(1, n + 1)
    return float(np.trapezoid(rsk, cov))


def eval_pair_raw_vs_calibrated(
    run_a: Path,
    run_b: Path,
    retrieval_dir: Path,
    *,
    calibrated: bool,
) -> dict:
    """Run exact `evaluate_pair_v2` logic with raw (T=1) vs validation-fitted T-scaled logits."""
    from sklearn.metrics import accuracy_score, f1_score

    nh_all = json.loads((retrieval_dir / "neighbors.json").read_text(encoding="utf-8"))
    by_path_nh = {r["path"]: r for r in nh_all}

    def load_npz_by_split(rd: Path):
        data = {}
        # Map split CSV paths in exact row order to the corresponding logits `.npz`!
        pairs = [
            ("validation.csv", "val_logits.npz"),
            ("test.csv", "test_logits.npz"),
            ("test_v2.csv", "test_v2_logits.npz"),
        ]
        temp = 1.0
        vj = rd / "validation.json"
        if vj.exists():
            temp = float(json.loads(vj.read_text(encoding="utf-8")).get("temperature", 1.0))
        use_t = temp if calibrated else 1.0
        for csv_fn, npz_fn in pairs:
            cp, npz_p = rd / csv_fn, rd / npz_fn
            if not (cp.exists() and npz_p.exists()):
                continue
            rows = records(cp)
            dd = np.load(npz_p, allow_pickle=False)
            logits = dd["logits"].astype(np.float64)
            labels = tuple(str(l) for l in dd["labels"])
            assert len(rows) == len(logits), f"Mismatch {cp} ({len(rows)}) vs {npz_p} ({len(logits)})"
            probs = softmax_np(logits, use_t)
            for r, p_vec in zip(rows, probs):
                pred_lbl = labels[int(p_vec.argmax())]
                data[r["path"]] = {
                    "path": r["path"],
                    "true_label": r["true_label"],
                    "predicted_label": pred_lbl,
                    "probs": p_vec,
                    "labels": labels,
                }
        return data, use_t

    preds_a, temp_a = load_npz_by_split(run_a)
    preds_b, temp_b = load_npz_by_split(run_b)
    labels = tuple(LABELS)

    val_paths = [
        r["path"] for r in nh_all
        if r.get("split_v2", r["split"]) == "validation" and r["path"] in preds_a and r["path"] in preds_b
    ]
    test_v1_paths = [
        r["path"] for r in nh_all
        if r["split"] == "test" and r["path"] in preds_a and r["path"] in preds_b
    ]
    test_v2_paths = [
        r["path"] for r in nh_all
        if r.get("split_v2") == "test" and r["path"] in preds_a and r["path"] in preds_b
    ]

    trust_a = trust_profile_generic([preds_a[p] for p in val_paths], labels)
    trust_b = trust_profile_generic([preds_b[p] for p in val_paths], labels)

    def score_case(p: str):
        pa = preds_a[p]["probs"]
        pb = preds_b[p]["probs"]
        det = detect_consensus_v2(pa, pb, by_path_nh[p]["neighbors"], labels, trust_a, trust_b)
        comb = {}
        for i, l in enumerate(labels):
            ms = 0.5 * (pa[i] * trust_a[l]["trust"] + pb[i] * trust_b[l]["trust"])
            comb[l] = 0.8 * ms + 0.2 * det["support"][l]
        cand = max(comb, key=comb.get)
        init = preds_a[p]["predicted_label"]
        margin = comb[cand] - comb[init]
        revise = (cand != init) and (det["support"][cand] >= 0.60) and (margin >= 0.12)
        return {
            "path": p,
            "true_label": preds_a[p]["true_label"],
            "initial": init,
            "candidate": cand,
            "revise_eligible": revise,
            **det,
        }

    # Strict validation-only threshold selection (identical rule to evaluate_pair_v2).
    val_cases = [score_case(p) for p in val_paths]
    val_agree = [c for c in val_cases if c["agreement"]]
    best_th, best_f1 = 0.48, -1.0
    for th in np.linspace(0.25, 0.70, 46):
        flags = [c["risk_score"] >= th for c in val_agree]
        errs = [c["initial"] != c["true_label"] for c in val_agree]
        tp = sum(f and e for f, e in zip(flags, errs))
        fp = sum(f and not e for f, e in zip(flags, errs))
        fn = sum(not f and e for f, e in zip(flags, errs))
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        cov = 1.0 - (sum(flags) / max(1, len(val_cases)))
        if cov >= 0.85 and f1 > best_f1:
            best_f1 = f1
            best_th = float(th)

    def summarize_split(paths: list[str]):
        rows_out = []
        for p in paths:
            c = score_case(p)
            flagged = c["agreement"] and (c["original_status"] == "review" or c["risk_score"] >= best_th)
            if c["revise_eligible"] and (flagged or not c["agreement"]):
                action, final = "revise", c["candidate"]
            elif flagged or (not c["agreement"] and c["risk_score"] >= best_th):
                action, final = "defer", ""
            else:
                action, final = "retain", c["initial"]
            rows_out.append({**c, "flagged_v2": flagged, "action": action, "final": final})

        agree = [r for r in rows_out if r["agreement"]]
        errs = [r for r in agree if r["initial"] != r["true_label"]]
        orig_f = [r for r in agree if r["original_status"] == "review"]
        new_f = [r for r in agree if r["flagged_v2"]]
        acc_rows = [r for r in rows_out if r["action"] != "defer"]
        rev_rows = [r for r in rows_out if r["action"] == "revise"]
        y_acc = [r["true_label"] for r in acc_rows]
        p_init = [r["initial"] for r in acc_rows]
        p_fin = [r["final"] for r in acc_rows]
        risks = np.array([r["risk_score"] for r in rows_out], dtype=np.float64)
        init_ok = np.array([r["initial"] == r["true_label"] for r in rows_out], dtype=np.float64)
        mean_ent_correct = float(np.mean([r["entropy_norm"] for r in rows_out if r["initial"] == r["true_label"]]))
        return {
            "total": len(rows_out),
            "accepted": len(acc_rows),
            "deferred": len(rows_out) - len(acc_rows),
            "coverage": round(len(acc_rows) / max(1, len(rows_out)), 5),
            "initial_acc_all": round(accuracy_score([r["true_label"] for r in rows_out], [r["initial"] for r in rows_out]), 5),
            "initial_acc_on_accepted": round(accuracy_score(y_acc, p_init), 5) if acc_rows else None,
            "final_acc_on_accepted": round(accuracy_score(y_acc, p_fin), 5) if acc_rows else None,
            "accepted_macro_f1": round(f1_score(y_acc, p_fin, labels=list(labels), average="macro", zero_division=0), 5) if acc_rows else None,
            "revised": len(rev_rows),
            "errors_fixed": int(sum(r["final"] == r["true_label"] for r in rev_rows)),
            "correct_lost": int(sum(r["initial"] == r["true_label"] for r in rev_rows)),
            "agreements": len(agree),
            "shared_errors": len(errs),
            "orig_detector_caught": int(sum(r["initial"] != r["true_label"] for r in orig_f)),
            "orig_shared_error_recall": round(sum(r["initial"] != r["true_label"] for r in orig_f) / len(errs), 5) if errs else None,
            "v2_detector_flagged": len(new_f),
            "v2_detector_caught": int(sum(r["initial"] != r["true_label"] for r in new_f)),
            "v2_shared_error_recall": round(sum(r["initial"] != r["true_label"] for r in new_f) / len(errs), 5) if errs else None,
            "v2_flag_precision": round(sum(r["initial"] != r["true_label"] for r in new_f) / len(new_f), 5) if new_f else None,
            "aurc_risk_ordering": round(_aurc(risks, init_ok), 5),
            "mean_norm_entropy_correct": round(mean_ent_correct, 5),
        }

    return {
        "mode": "temperature_calibrated" if calibrated else "raw_logits",
        "temperatures": {run_a.name: round(temp_a, 5), run_b.name: round(temp_b, 5)},
        "risk_threshold_val": round(best_th, 4),
        "val_error_flag_f1": round(best_f1, 5),
        "validation": summarize_split(val_paths),
        "test_v1_frozen": summarize_split(test_v1_paths),
        "test_v2_expanded": summarize_split(test_v2_paths),
    }


def run_calibrated_selective_and_matched_coverage(
    runs_root: Path = RUNS_ROOT,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict:
    """Compare raw vs T-scaled consensus detector and compute matched 85.12% Cornell metrics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_a = runs_root / "6class_convnext_tiny_original"
    run_b = runs_root / "6class_efficientnet_b3_original"
    ret_dir = runs_root / "retrieval_meta"

    raw_cmp = eval_pair_raw_vs_calibrated(run_a, run_b, ret_dir, calibrated=False)
    cal_cmp = eval_pair_raw_vs_calibrated(run_a, run_b, ret_dir, calibrated=True)

    # Also test the exact masked pair if we want? `masked` pair also has val/test_v1/test_v2 logits!
    run_ma = runs_root / "6class_efficientnet_b0_masked"
    run_mb = runs_root / "6class_resnet18_masked"
    masked_raw = eval_pair_raw_vs_calibrated(run_mb, run_ma, ret_dir, calibrated=False)
    masked_cal = eval_pair_raw_vs_calibrated(run_mb, run_ma, ret_dir, calibrated=True)

    # Exact V1 Cornell verification from `results/cornell/decisions.csv`.
    v1_rows = records(Path("results/cornell/decisions.csv"))
    v1_acc = [r for r in v1_rows if r["action"] != "defer"]
    v1_scab = [r for r in v1_acc if r["true_label"] == "scab"]
    v1_rev = [r for r in v1_rows if r["action"] == "revise"]
    v1_target_n = len(v1_acc)  # 1,327 (85.12% coverage)
    v1_summary = {
        "total": len(v1_rows),
        "accepted": v1_target_n,
        "coverage": round(v1_target_n / len(v1_rows), 5),
        "initial_acc_on_accepted": round(sum(r["initial"] == r["true_label"] for r in v1_acc) / len(v1_acc), 5),
        "final_acc_on_accepted": round(sum(r["final"] == r["true_label"] for r in v1_acc) / len(v1_acc), 5),
        "errors_fixed": int(sum(r["final"] == r["true_label"] for r in v1_rev)),
        "correct_lost": int(sum(r["initial"] == r["true_label"] for r in v1_rev)),
        "scab_accepted_n": len(v1_scab),
        "scab_final_acc": round(sum(r["final"] == "scab" for r in v1_scab) / max(1, len(v1_scab)), 5),
        "scab_error_breakdown_final": {
            "correct_scab": int(sum(r["final"] == "scab" for r in v1_scab)),
            "scab_to_rust": int(sum(r["final"] == "rust" for r in v1_scab)),
            "scab_to_healthy": int(sum(r["final"] == "healthy" for r in v1_scab)),
            "scab_to_other": int(sum(r["final"] not in ("scab", "rust", "healthy") for r in v1_scab)),
        },
    }

    # Exact matched V1 coverage (n=1,327, 85.12%) on Cornell 2020 for both V2 pairs.
    # NOTE: eval_cornell_v2.py already fed validation-fitted T-scaled logits into detect_consensus_v2.
    cornell_orig_rows = records(runs_root / "cornell_v2/cornell_decisions_v2.csv")
    cornell_mask_rows = records(runs_root / "cornell_v2_masked/cornell_decisions_v2.csv")

    matched_orig = compute_matched_coverage_metrics(cornell_orig_rows, v1_target_n)
    matched_mask = compute_matched_coverage_metrics(cornell_mask_rows, v1_target_n)

    # Also record original operating point (th=0.29) breakdown for completeness.
    orig_op = json.loads((runs_root / "cornell_v2/cornell_v2_metrics.json").read_text(encoding="utf-8"))["selective_pair_v2"]
    mask_op = json.loads((runs_root / "cornell_v2_masked/cornell_v2_metrics.json").read_text(encoding="utf-8"))["selective_pair_v2"]

    def _scab_breakdown_op(rows):
        sc = [r for r in rows if r["action"] != "defer" and r["true_label"] == "scab"]
        c = Counter(r["final"] for r in sc)
        return {
            "scab_accepted_n": len(sc),
            "scab_final_acc": round(c.get("scab", 0) / max(1, len(sc)), 5),
            "correct_scab": int(c.get("scab", 0)),
            "scab_to_rust": int(c.get("rust", 0)),
            "scab_to_healthy": int(c.get("healthy", 0)),
            "scab_to_other": int(sum(v for k, v in c.items() if k not in ("scab", "rust", "healthy"))),
        }

    # Build concise comparison chart.
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # Left: Coverage & AURC impact of T-scaled logits on internal `test_v2` (n=812)
    ax = axes[0]
    cats = ["Orig Pair\nRaw (T=1)", "Orig Pair\nCal (val T)", "Masked Pair\nRaw (T=1)", "Masked Pair\nCal (val T)"]
    covs = [
        100 * raw_cmp["test_v2_expanded"]["coverage"],
        100 * cal_cmp["test_v2_expanded"]["coverage"],
        100 * masked_raw["test_v2_expanded"]["coverage"],
        100 * masked_cal["test_v2_expanded"]["coverage"],
    ]
    accs = [
        100 * raw_cmp["test_v2_expanded"]["final_acc_on_accepted"],
        100 * cal_cmp["test_v2_expanded"]["final_acc_on_accepted"],
        100 * masked_raw["test_v2_expanded"]["final_acc_on_accepted"],
        100 * masked_cal["test_v2_expanded"]["final_acc_on_accepted"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, covs, width=w, color="#4299e1", label="Coverage (%)")
    b2 = ax.bar(x + w / 2, accs, width=w, color="#2e8b65", label="Accepted Accuracy (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylim(82, 102.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Effect of Val-Fitted T-Scaling on test_v2 (n=812)", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Right: Matched 85.12% Cornell coverage comparison vs V1
    ax = axes[1]
    labels_c = ["V1 CNN Pair\n(85.1% cov)", "V2 Masked Pair\n(85.1% cov)", "V2 Orig Pair\n(85.1% cov)", "V2 Orig Pair\n(val op, 60.6%)"]
    acc_c = [
        100 * v1_summary["final_acc_on_accepted"],
        100 * matched_mask["final_acc_on_accepted"],
        100 * matched_orig["final_acc_on_accepted"],
        100 * orig_op["final_acc_on_accepted"],
    ]
    scab_c = [
        100 * v1_summary["scab_final_acc"],
        100 * matched_mask["scab_final_acc"],
        100 * matched_orig["scab_final_acc"],
        100 * orig_op["external_scab_accepted_acc"],
    ]
    x2 = np.arange(len(labels_c))
    b1 = ax.bar(x2 - w / 2, acc_c, width=w, color="#176345", label="Accepted Accuracy (%)")
    b2 = ax.bar(x2 + w / 2, scab_c, width=w, color="#d69e2e", label="Accepted Scab Acc (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylim(0, 108)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels_c, fontsize=8.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Cornell 2020 Selective Comparison (n=1,559)", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(artifacts_dir / "calibrated_selective_comparison.png", dpi=150)
    plt.close(fig)

    out = {
        "orig_pair_convnext_effnetb3": {
            "raw": raw_cmp,
            "temperature_calibrated": cal_cmp,
        },
        "masked_pair_resnet18_effnetb0": {
            "raw": masked_raw,
            "temperature_calibrated": masked_cal,
        },
        "cornell_matched_v1_coverage_85_12": {
            "note": (
                "Cornell V2 decisions were already generated with validation-fitted T-scaled logits "
                "(leafy/v2/eval_cornell_v2.py line 110). Matched-coverage ranks all 1,559 Cornell "
                "images by ascending risk_score and takes top n=1,327 (85.12% cov), matching V1 exactly."
            ),
            "v1_verified": v1_summary,
            "v2_orig_pair_matched_85_12": matched_orig,
            "v2_masked_pair_matched_85_12": matched_mask,
            "v2_orig_pair_val_cutoff_0_29": {**orig_op, "scab_breakdown": _scab_breakdown_op(cornell_orig_rows)},
            "v2_masked_pair_val_cutoff_0_29": {**mask_op, "scab_breakdown": _scab_breakdown_op(cornell_mask_rows)},
        },
    }
    (artifacts_dir / "calibrated_selective_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved calibrated_selective_analysis.json and calibrated_selective_comparison.png", flush=True)
    return out


def main():
    cal = run_calibrated_selective_and_matched_coverage()
    print("=== Calibrated vs Raw (orig pair, test_v2) ===")
    print("RAW:", json.dumps(cal["orig_pair_convnext_effnetb3"]["raw"]["test_v2_expanded"], indent=2))
    print("CAL:", json.dumps(cal["orig_pair_convnext_effnetb3"]["temperature_calibrated"]["test_v2_expanded"], indent=2))
    print("=== Cornell Matched 85.12% Coverage ===")
    print(json.dumps(cal["cornell_matched_v1_coverage_85_12"]["v2_orig_pair_matched_85_12"], indent=2))
    print(json.dumps(cal["cornell_matched_v1_coverage_85_12"]["v2_masked_pair_matched_85_12"], indent=2))
    ood = run_ood_evaluation()
    print("=== OOD Summary (convnext_tiny) ===")
    print(json.dumps(ood["models"]["6class_convnext_tiny_original"], indent=2))


if __name__ == "__main__":
    main()
