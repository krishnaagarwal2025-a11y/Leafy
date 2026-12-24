"""Helpers for integrating Leafy V2 quality checks, OOD warnings, and TTA into Streamlit.

All helpers work safely both with and without `cv2` (CPU-only Streamlit Cloud wheels).
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from leafy.v2.quality import assess_image_quality, check_ood, softmax_np, tta_views
from leafy.v2.segment import HAS_CV2, isolate_with_meta

PINNED_REPOS = {
    "JasonYangCode/AppleLeaf9": "0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2",
    "spMohanty/PlantVillage-Dataset": "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a",
}


def inspect_upload(image: Image.Image, *, preview_mask: bool = False) -> dict:
    """Run non-blocking image quality & optional leaf-framing diagnostics on an uploaded photo."""
    if HAS_CV2:
        masked_img, alpha, mask_meta = isolate_with_meta(image, mode="adaptive")
    else:
        masked_img, alpha, mask_meta = None, None, {"strategy": "cv2_unavailable", "applied": False, "fg_frac": 0.0}
    quality = assess_image_quality(image, mask_meta if HAS_CV2 else None)
    return {
        "quality": quality,
        "mask_meta": mask_meta,
        "masked_preview": masked_img if (preview_mask and HAS_CV2) else None,
        "alpha": alpha if (preview_mask and HAS_CV2) else None,
        "has_cv2": HAS_CV2,
    }


def reference_v2(record: dict) -> bytes:
    """Read or fetch a pinned public training/example image from AppleLeaf9 or PlantVillage."""
    from leafy.download import blob_hash, fetch

    repo = record.get("repo", "JasonYangCode/AppleLeaf9")
    rev = record.get("source_revision", "")
    if repo not in PINNED_REPOS or rev != PINNED_REPOS[repo]:
        raise ValueError(f"Unpinned source repository/revision: {repo}@{rev}")
    rel = record["path"]
    for root in (Path("data/v2/raw"), Path("data/raw/appleleaf9")):
        target = root / rel
        if target.resolve().is_relative_to(root.resolve()) and target.is_file():
            data = target.read_bytes()
            if not record.get("blob_sha") or blob_hash(data) == record["blob_sha"]:
                return data
    url = f"https://raw.githubusercontent.com/{repo}/{rev}/" + quote(record["source_path"], safe="/")
    data = fetch(url)
    if record.get("blob_sha") and blob_hash(data) != record["blob_sha"]:
        raise ValueError(f"Image checksum mismatch for {rel}")
    return data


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
