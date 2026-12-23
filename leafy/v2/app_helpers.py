"""Helpers for integrating Leafy V2 quality checks, OOD warnings, and TTA into Streamlit."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from leafy.v2.quality import assess_image_quality, check_ood, softmax_np, tta_views
from leafy.v2.segment import isolate_with_meta


def inspect_upload(image: Image.Image, *, preview_mask: bool = False) -> dict:
    """Run non-blocking image quality & leaf-framing diagnostics on an uploaded photo."""
    masked_img, alpha, mask_meta = isolate_with_meta(image, mode="adaptive")
    quality = assess_image_quality(image, mask_meta)
    return {
        "quality": quality,
        "mask_meta": mask_meta,
        "masked_preview": masked_img if preview_mask else None,
        "alpha": alpha if preview_mask else None,
    }


def load_v2_registry(base_dir: Path = Path("artifacts/v2/expanded_runs")) -> list[dict]:
    """Discover completed local V2 checkpoints without affecting V1 defaults."""
    found = []
    if not base_dir.exists():
        return found
    for meta_path in sorted(base_dir.glob("*/run_meta.json")):
        ckpt = meta_path.parent / "best.pt"
        if not ckpt.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        val_json = meta_path.parent / "validation.json"
        val_info = json.loads(val_json.read_text(encoding="utf-8")) if val_json.exists() else {}
        found.append(
            {
                "name": meta_path.parent.name,
                "dir": str(meta_path.parent),
                "checkpoint": str(ckpt),
                "model": meta.get("model"),
                "mode": meta.get("mode"),
                "labels": meta.get("labels", []),
                "size": meta.get("size", 224),
                "val_macro_f1": meta.get("best_val_macro_f1"),
                "temperature": val_info.get("temperature", 1.0),
            }
        )
    return found


def predict_v2_single(
    image: Image.Image,
    entry: dict,
    *,
    use_tta: bool = True,
    max_clip_sim: float | None = None,
    ood_thresholds: dict | None = None,
) -> dict:
    """Run calibrated V2 prediction + optional 4-view TTA + OOD warning on a single photo."""
    import numpy as np
    import torch
    from torchvision import transforms as T

    from leafy.v2.segment import view
    from leafy.v2.train import build_backbone

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(entry["checkpoint"], map_location=device, weights_only=True)
    labels = ck["config"]["labels"]
    size = ck["config"].get("size", entry.get("size", 224))
    remove_bg = entry.get("mode") == "masked"
    temp = float(ck.get("temperature", entry.get("temperature", 1.0)))

    net, _, _, _ = build_backbone(entry["model"], len(labels), pretrained=False)
    net.load_state_dict(ck["model"])
    net.eval().to(device)

    prep = view(image, size, remove=remove_bg, mode="adaptive")[0]
    views = tta_views(prep, size) if use_tta else [prep]
    norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    x = torch.stack([norm(v) for v in views]).to(device)
    with torch.inference_mode():
        logits = net(x).float().mean(dim=0).cpu().numpy()
    probs = softmax_np(logits[None, :], temperature=temp)[0]
    best_idx = int(probs.argmax())
    ood = check_ood(max_clip_sim, logits, ood_thresholds) if max_clip_sim is not None else None
    return {
        "model": entry["name"],
        "predicted_label": labels[best_idx],
        "confidence": float(probs[best_idx]),
        "temperature": round(temp, 4),
        "probabilities": {l: float(p) for l, p in zip(labels, probs)},
        "ood": ood,
        "tta": use_tta,
    }
