"""Phase 3 inference quality, TTA/multi-crop, OOD detection, and calibration utilities."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FILL = (124, 116, 104)


def assess_image_quality(image: Image.Image, mask_meta: dict | None = None) -> dict:
    """Inspect blur, exposure, resolution, aspect ratio, and optional leaf framing.

    Uses OpenCV when installed and falls back cleanly to pure-NumPy luminance &
    discrete Laplacian variance on CPU-only environments without `cv2`.
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    try:
        import cv2

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except ImportError:
        gray_f = (
            0.299 * rgb[:, :, 0].astype(np.float64)
            + 0.587 * rgb[:, :, 1].astype(np.float64)
            + 0.114 * rgb[:, :, 2].astype(np.float64)
        )
        gray = gray_f
        if min(h, w) >= 3:
            lap = (
                gray_f[:-2, 1:-1]
                + gray_f[2:, 1:-1]
                + gray_f[1:-1, :-2]
                + gray_f[1:-1, 2:]
                - 4.0 * gray_f[1:-1, 1:-1]
            )
            blur_var = float(lap.var())
        else:
            blur_var = 0.0
    brightness = float(gray.mean())
    dark_clip = float((gray <= 8).mean())
    bright_clip = float((gray >= 247).mean())
    aspect = float(max(w, h) / max(1, min(w, h)))

    warnings: list[str] = []
    if min(w, h) < 128:
        warnings.append(f"Low resolution ({w}x{h}px); use at least 224px on the shorter side.")
    if aspect > 2.2:
        warnings.append(f"Wide aspect ratio ({aspect:.2f}:1); crop closer around a single leaf.")
    if blur_var < 35.0:
        warnings.append(f"Image may be blurry (sharpness score {blur_var:.1f}).")
    if brightness < 45.0 or dark_clip > 0.35:
        warnings.append("Image is underexposed / very dark; improve lighting.")
    elif brightness > 215.0 or bright_clip > 0.35:
        warnings.append("Image is overexposed / washed out; reduce glare.")
    if mask_meta is not None:
        fg = float(mask_meta.get("fg_frac", 0.0))
        if mask_meta.get("applied"):
            if fg < 0.12:
                warnings.append("Leaf occupies a small share of the frame; move closer.")
            elif fg > 0.94:
                warnings.append("Leaf fills nearly the whole frame; include a slight margin.")

    return {
        "width": w,
        "height": h,
        "aspect_ratio": round(aspect, 3),
        "blur_score": round(blur_var, 2),
        "mean_brightness": round(brightness, 2),
        "dark_clip_frac": round(dark_clip, 4),
        "bright_clip_frac": round(bright_clip, 4),
        "warnings": warnings,
        "ok": len(warnings) == 0,
    }


def tta_views(image: Image.Image, size: int) -> list[Image.Image]:
    """Aspect-ratio-preserving multi-crop & flip views for test-time augmentation.

    Returns 4 deterministic views:
    1. Full padded original (preserves full leaf & edge necrosis)
    2. Horizontal flip of full padded original
    3. Gentle 88% centered crop padded (reduces peripheral background noise)
    4. Horizontal flip of centered crop
    """
    src = ImageOps.exif_transpose(image).convert("RGB")
    full = ImageOps.pad(src, (size, size), color=FILL, method=Image.Resampling.LANCZOS)
    w, h = src.size
    dx, dy = int(round(w * 0.06)), int(round(h * 0.06))
    cropped = src.crop((dx, dy, max(dx + 16, w - dx), max(dy + 16, h - dy)))
    zoom = ImageOps.pad(cropped, (size, size), color=FILL, method=Image.Resampling.LANCZOS)
    return [full, ImageOps.mirror(full), zoom, ImageOps.mirror(zoom)]


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    z = np.asarray(logits, dtype=np.float64) / t
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll_score(logits: np.ndarray, targets: np.ndarray, temperature: float = 1.0) -> float:
    probs = softmax_np(logits, temperature)
    y = np.asarray(targets, dtype=np.int64)
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(p).mean())


def ece_score(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Top-label equal-width Expected Calibration Error + per-bin reliability data."""
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo if i == 0 else conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt:
            avg_conf = float(conf[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += (cnt / n) * abs(avg_acc - avg_conf)
            bins.append(
                {
                    "bin": i,
                    "lower": round(float(lo), 2),
                    "upper": round(float(hi), 2),
                    "count": cnt,
                    "confidence": avg_conf,
                    "accuracy": avg_acc,
                }
            )
        else:
            bins.append(
                {
                    "bin": i,
                    "lower": round(float(lo), 2),
                    "upper": round(float(hi), 2),
                    "count": 0,
                    "confidence": None,
                    "accuracy": None,
                }
            )
    return float(ece), bins


def fit_temperature(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    """Fit a single positive temperature scalar strictly on validation logits (minimizing NLL)."""
    from scipy.optimize import minimize_scalar

    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=np.int64)
    res = minimize_scalar(
        lambda log_t: nll_score(logits, targets, math.exp(log_t)),
        bounds=(-2.0, 3.0),
        method="bounded",
    )
    return float(math.exp(res.x))


def calibrate_ood_thresholds(
    val_max_sims: np.ndarray,
    val_logits: np.ndarray | None = None,
    quantile: float = 0.02,
) -> dict:
    """Calibrate unknown/OOD thresholds strictly from validation in-distribution samples.

    Uses:
    - Minimum top-1 CLIP cosine similarity to training set (lower = farther OOD)
    - Optional negative free-energy / max-softmax-probability floor
    """
    sims = np.asarray(val_max_sims, dtype=np.float64)
    out = {
        "clip_sim_threshold": float(np.quantile(sims, quantile)),
        "clip_sim_p05": float(np.quantile(sims, 0.05)),
        "clip_sim_median": float(np.median(sims)),
        "quantile": quantile,
    }
    if val_logits is not None:
        probs = softmax_np(val_logits, 1.0)
        msp = probs.max(axis=1)
        out["msp_threshold"] = float(np.quantile(msp, quantile))
        # Energy = -logsumexp(logits) (higher = more OOD)
        z = np.asarray(val_logits, dtype=np.float64)
        m = z.max(axis=1, keepdims=True)
        energy = -(m[:, 0] + np.log(np.exp(z - m).sum(axis=1)))
        out["energy_threshold"] = float(np.quantile(energy, 1.0 - quantile))
    return out


def check_ood(
    max_clip_sim: float,
    logits: np.ndarray | None = None,
    thresholds: dict | None = None,
) -> dict:
    """Flag potential non-leaf or unknown-disease uploads using validation-calibrated rules."""
    th = thresholds or {"clip_sim_threshold": 0.62, "msp_threshold": 0.35}
    reasons: list[str] = []
    if max_clip_sim < th["clip_sim_threshold"]:
        reasons.append(
            f"Low visual similarity to apple leaf dataset ({max_clip_sim:.3f} < {th['clip_sim_threshold']:.3f})."
        )
    msp = None
    energy = None
    if logits is not None:
        p = softmax_np(np.asarray(logits)[None, :], 1.0)[0]
        msp = float(p.max())
        z = np.asarray(logits, dtype=np.float64)
        m = z.max()
        energy = float(-(m + np.log(np.exp(z - m).sum())))
        if "msp_threshold" in th and msp < th["msp_threshold"]:
            reasons.append(f"Very low model confidence ({msp:.1%} < {th['msp_threshold']:.1%}).")
        if "energy_threshold" in th and energy > th["energy_threshold"]:
            reasons.append(f"High OOD energy score ({energy:.2f} > {th['energy_threshold']:.2f}).")
    return {
        "is_ood": len(reasons) > 0,
        "max_clip_similarity": round(float(max_clip_sim), 4),
        "msp": round(msp, 4) if msp is not None else None,
        "energy": round(energy, 4) if energy is not None else None,
        "reasons": reasons,
    }


def save_reliability_diagram(bins: list[dict], ece: float, title: str, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = [b for b in bins if b["count"] > 0]
    xs = [b["confidence"] for b in valid]
    ys = [b["accuracy"] for b in valid]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 1], [0, 1], "--", color="#888", label="Perfect calibration")
    ax.bar(xs, ys, width=0.085, alpha=0.82, edgecolor="#1c5d43", color="#2e8b65", label="Observed accuracy")
    for b in valid:
        ax.plot([b["confidence"], b["confidence"]], [b["confidence"], b["accuracy"]], color="#c0392b", lw=1.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"{title}\nECE = {ece:.4f}", fontsize=9.5)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
