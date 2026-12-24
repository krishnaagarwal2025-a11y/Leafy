"""Disease-aware foreground leaf isolation with legacy diagnostic comparison.

The original V2 HSV-green contour mask (preserved as `isolate_legacy`) created a
severe class/source shortcut: it masked ~91% of PlantVillage studio images, only
~8% of AppleLeaf9 field images, and 0% of powdery mildew images.

The upgraded `isolate` function handles both studio and natural field images:
1. Studio/uniform backgrounds are detected via low border color spread and
   segmented in CIELAB color space so white powdery mildew, brown necrotic
   lesions, and edge damage are retained equally well.
2. Natural/field backgrounds use a vegetation + symptom (rust/necrosis/powdery)
   center-prior trimap refined with compact GrabCut, followed by hole filling
   and conservative dilation so disease symptoms are never punched out.
"""

from __future__ import annotations

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    HAS_CV2 = False
import numpy as np
from PIL import Image, ImageOps

FILL = (124, 116, 104)


def isolate_legacy(image: Image.Image) -> tuple[Image.Image, Image.Image | None]:
    """Original HSV-green contour mask kept strictly for controlled diagnostics."""
    image = image.convert("RGB")
    if not HAS_CV2:
        return image, None
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    scale = min(1.0, 320 / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))))
    hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))
    seed = ((hue >= 18) & (hue <= 95) & (sat >= 38) & (val >= 28)).astype("uint8")
    if min(seed.shape) < 24:
        return image, None
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return image, None
    largest = max(contours, key=cv2.contourArea)
    mask = cv2.drawContours(np.zeros_like(seed), [largest], -1, 1, cv2.FILLED)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if (
        not 0.14 < mask.mean() < 0.88
        or border.mean() > 0.22
        or (seed * mask).sum() < 0.72 * seed.sum()
        or mask[mask.shape[0] // 2, mask.shape[1] // 2] == 0
    ):
        return image, None
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    alpha = cv2.resize(cv2.GaussianBlur(mask * 255, (7, 7), 1.5), (w, h))
    alpha_img = Image.fromarray(alpha)
    result = Image.composite(image, Image.new("RGB", image.size, FILL), alpha_img)
    return result, alpha_img


def _border_pixels(arr: np.ndarray, frac: float = 0.06) -> np.ndarray:
    h, w = arr.shape[:2]
    b = max(2, int(round(min(h, w) * frac)))
    return np.concatenate(
        [
            arr[:b, :].reshape(-1, arr.shape[-1]),
            arr[-b:, :].reshape(-1, arr.shape[-1]),
            arr[b:-b, :b].reshape(-1, arr.shape[-1]),
            arr[b:-b, -b:].reshape(-1, arr.shape[-1]),
        ],
        axis=0,
    )


def _is_uniform_background(lab: np.ndarray) -> tuple[bool, np.ndarray, float]:
    border = _border_pixels(lab).astype(np.float32)
    median = np.median(border, axis=0)
    dists = np.linalg.norm(border - median, axis=1)
    # Robust spread: 75th percentile distance from border median in LAB space.
    spread = float(np.percentile(dists, 75))
    low_sat_frac = float((np.linalg.norm(border[:, 1:] - 128.0, axis=1) < 22.0).mean())
    uniform = (spread < 24.0) or (spread < 32.0 and low_sat_frac > 0.75)
    return uniform, median, spread


def _select_main_component(binary: np.ndarray) -> np.ndarray:
    """Keep the leaf component overlapping the central region, filling internal holes."""
    h, w = binary.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(binary, dtype=np.uint8)
    cy, cx = h / 2.0, w / 2.0
    diag = np.hypot(h, w)
    # Central focus box (middle 40%)
    y0, y1 = int(h * 0.30), int(h * 0.70)
    x0, x1 = int(w * 0.30), int(w * 0.70)
    best_label = 0
    best_score = -1.0
    for idx in range(1, num_labels):
        area = stats[idx, cv2.CC_STAT_AREA]
        if area < 0.02 * h * w:
            continue
        center_overlap = (labels[y0:y1, x0:x1] == idx).mean()
        dist = np.hypot(centroids[idx, 0] - cx, centroids[idx, 1] - cy) / diag
        score = area * (0.35 + center_overlap * 2.5) * max(0.25, 1.0 - dist)
        if score > best_score:
            best_score = score
            best_label = idx
    if best_label == 0:
        return np.zeros_like(binary, dtype=np.uint8)
    main = (labels == best_label).astype(np.uint8)
    contours, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(binary, dtype=np.uint8)
    filled = cv2.drawContours(np.zeros_like(main), [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return filled


def _studio_mask(lab: np.ndarray, median: np.ndarray, spread: float) -> np.ndarray:
    """Segment foreground leaf on a uniform studio backdrop in CIELAB space."""
    diff = np.linalg.norm(lab.astype(np.float32) - median, axis=2)
    # Adaptive threshold driven by border noise floor, capped to preserve pale powdery mildew.
    thresh = np.clip(max(12.0, spread * 1.35), 12.0, 28.0)
    fg = (diff > thresh).astype(np.uint8)
    # Also retain strongly green or warm necrotic pixels even if close in luminance.
    a_chan = lab[:, :, 1].astype(np.float32) - 128.0
    b_chan = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_chan, b_chan)
    bg_chroma = float(np.hypot(median[1] - 128.0, median[2] - 128.0))
    if bg_chroma < 18.0:
        fg |= (chroma > bg_chroma + 14.0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return _select_main_component(fg)


def _field_mask(small_rgb: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Segment a centered apple leaf in a natural/field photo via symptom-aware GrabCut."""
    h, w = small_rgb.shape[:2]
    bgr = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)

    # Excess Green index (captures healthy, chlorotic, and shaded leaf regions).
    r, g, b = [c.astype(np.float32) for c in cv2.split(small_rgb)]
    exg = 2.0 * g - r - b
    green = ((exg > 18.0) | ((hue >= 22) & (hue <= 98) & (sat >= 28) & (val >= 25))).astype(np.uint8)

    # Warm disease symptoms: rust pustules, Alternaria/scab/black-rot brown necrosis.
    symptom_warm = ((hue >= 5) & (hue <= 36) & (sat >= 35) & (val >= 25)).astype(np.uint8)

    # Powdery mildew coating: bright low-saturation white/gray pixels near green/symptom tissue.
    pale = ((sat <= 48) & (val >= 115)).astype(np.uint8)
    leaf_hint = cv2.dilate((green | symptom_warm).astype(np.uint8), np.ones((15, 15), np.uint8))
    powdery = (pale & leaf_hint).astype(np.uint8)

    # Combined candidate mask (avoid pure blue sky at high value/hue 98-140).
    sky = ((hue >= 96) & (hue <= 145) & (sat >= 25) & (val >= 120)).astype(np.uint8)
    candidate = ((green | symptom_warm | powdery) & (1 - sky)).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    # Build GrabCut trimap with conservative center prior.
    yy, xx = np.ogrid[:h, :w]
    ellipse = (((yy - h / 2.0) / (h * 0.42)) ** 2 + ((xx - w / 2.0) / (w * 0.42)) ** 2) <= 1.0
    inner = (((yy - h / 2.0) / (h * 0.24)) ** 2 + ((xx - w / 2.0) / (w * 0.24)) ** 2) <= 1.0

    # Estimate border color distance to spot blurred background.
    border_lab = _border_pixels(lab).astype(np.float32)
    b_med = np.median(border_lab, axis=0)
    b_dist = np.linalg.norm(lab.astype(np.float32) - b_med, axis=2)

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[ellipse & (candidate == 1)] = cv2.GC_PR_FGD
    gc_mask[inner & (candidate == 1)] = cv2.GC_FGD
    # Hard background: outer thin strip matching sky or very strong border-color match without green center.
    outer = np.ones((h, w), dtype=bool)
    margin_y, margin_x = max(2, h // 18), max(2, w // 18)
    outer[margin_y : h - margin_y, margin_x : w - margin_x] = False
    gc_mask[outer & (sky == 1)] = cv2.GC_BGD
    gc_mask[outer & (b_dist < 14.0) & (inner == 0)] = cv2.GC_BGD

    # GrabCut requires at least one FG and one BG pixel.
    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    if has_fg and has_bg:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            refined = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
        except cv2.error:
            refined = candidate
    else:
        refined = candidate

    # Keep main central component and fill holes so white powder & dark lesions survive.
    refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    main = _select_main_component(refined)
    if main.mean() < 0.08 and candidate.mean() >= 0.08:
        main = _select_main_component(candidate)
    return main


def isolate_with_meta(
    image: Image.Image, *, mode: str = "adaptive", max_side: int = 256
) -> tuple[Image.Image, Image.Image | None, dict]:
    """Isolate foreground apple leaf and return diagnostic metadata."""
    image = image.convert("RGB")
    if not HAS_CV2:
        return image, None, {"strategy": "cv2_unavailable", "applied": False, "fg_frac": 0.0}
    if mode == "legacy":
        res, alpha = isolate_legacy(image)
        frac = float(np.asarray(alpha).mean() / 255.0) if alpha is not None else 0.0
        return res, alpha, {"strategy": "legacy", "applied": alpha is not None, "fg_frac": frac}

    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    if min(h, w) < 24:
        return image, None, {"strategy": "too_small", "applied": False, "fg_frac": 0.0}

    scale = min(1.0, max_side / max(h, w))
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)

    uniform, median, spread = _is_uniform_background(lab)
    if uniform:
        strategy = "studio_lab"
        mask = _studio_mask(lab, median, spread)
        # If studio mask missed, try field fallback.
        if not (0.05 < mask.mean() < 0.96):
            strategy = "field_grabcut_fallback"
            mask = _field_mask(small, lab)
    else:
        strategy = "field_grabcut"
        mask = _field_mask(small, lab)

    fg_frac = float(mask.mean())
    if not (0.05 < fg_frac < 0.96):
        return image, None, {
            "strategy": strategy + "_fallback_orig",
            "applied": False,
            "fg_frac": fg_frac,
            "uniform_bg": uniform,
            "border_spread": round(spread, 2),
        }

    # Conservative dilation to keep edge necrosis, leaf serrations, and powdery edges intact.
    ksize = max(7, int(round(min(sh, sw) * 0.045)) | 1)
    mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
    # Smooth feathered alpha to avoid harsh synthetic contour shortcuts.
    blur_k = max(5, (ksize // 2) * 2 + 1)
    alpha_small = cv2.GaussianBlur(mask.astype(np.float32) * 255.0, (blur_k, blur_k), 1.6)
    alpha_full = np.clip(cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR), 0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(alpha_full)
    result = Image.composite(image, Image.new("RGB", image.size, FILL), alpha_img)
    return result, alpha_img, {
        "strategy": strategy,
        "applied": True,
        "fg_frac": float(alpha_full.mean() / 255.0),
        "uniform_bg": uniform,
        "border_spread": round(spread, 2),
    }


def isolate(image: Image.Image) -> tuple[Image.Image, Image.Image | None]:
    """Return an RGB image with background suppressed and its alpha mask (or None)."""
    result, alpha, _ = isolate_with_meta(image, mode="adaptive")
    return result, alpha


def view(image: Image.Image, size: int, remove: bool = True, *, mode: str = "adaptive") -> tuple[Image.Image, bool]:
    """Aspect-ratio-preserving view with optional foreground leaf isolation."""
    source = ImageOps.exif_transpose(image).convert("RGB")
    source.thumbnail((384, 384), Image.Resampling.LANCZOS)
    if remove:
        photo, mask, _ = isolate_with_meta(source, mode=mode)
        applied = mask is not None
    else:
        photo, applied = source, False
    return ImageOps.pad(photo, (size, size), color=FILL, method=Image.Resampling.LANCZOS), applied
