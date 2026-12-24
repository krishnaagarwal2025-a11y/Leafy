"""Leafy V2 single-photo inference pipeline (CPU-safe, zero API keys, optional cv2).

Default production pair:
- Primary:   6class_convnext_tiny_original (224px, val-fitted T, 98.77% V2+TTA / 81.01% Cornell)
- Secondary: 6class_efficientnet_b3_original (300px, val-fitted T, 98.52% V2+TTA / 79.22% Cornell)
- Retrieval: CLIP ViT-B/32 (512-d, L2-norm) over 5,411 deduplicated V2 training embeddings
- Detector:  Upgraded `detect_consensus_v2` (retrieval support, entropy, JS div, trust)
- OOD:       Validation-calibrated CLIP similarity + MSP + free energy (`ood_calibration.json`)
- Optional:  `6class_resnet18_masked` lazy-loaded only when `cv2` is installed and requested
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.inference import gradcam
from leafy.v2.quality import check_ood, softmax_np, tta_views
from leafy.v2.release import resolve_asset
from leafy.v2.research_v2 import detect_consensus_v2
from leafy.v2.segment import FILL, HAS_CV2, view
from leafy.v2.train import build_backbone

V2_MODEL_KEYS = ("convnext_tiny", "efficientnet_b3")
V2_DISPLAY_NAMES = {
    "convnext_tiny": "ConvNeXt-Tiny (V2)",
    "efficientnet_b3": "EfficientNet-B3 (V2)",
    "resnet18_masked": "ResNet-18 Masked (V2)",
}
V2_META_NAMES = {
    "convnext_tiny": "convnext_tiny_original",
    "efficientnet_b3": "efficientnet_b3_original",
}
V2_RUN_NAMES = {
    "convnext_tiny": "6class_convnext_tiny_original",
    "efficientnet_b3": "6class_efficientnet_b3_original",
}


def _explain_v2(det: dict, action: str, revise_eligible: bool) -> str:
    if action == "defer":
        if not det["agreement"]:
            return (
                "The two V2 models disagreed with elevated risk score. "
                "Human inspection is recommended before assigning a final label."
            )
        reasons = ", ".join(r.replace("_", " ") for r in det.get("flag_reasons", []))
        detail = f" ({reasons})" if reasons else ""
        return (
            f"Both models agreed, but the V2 failure detector flagged elevated shared-error risk{detail}. "
            "Deferred for human review."
        )
    if action == "revise":
        return (
            "The second-look evidence rule selected an alternative class backed by "
            "at least 60% weighted neighbor support and the required score margin."
        )
    if revise_eligible:
        return "Alternative candidate did not trigger override; retained primary V2 prediction."
    return "Both V2 models agreed with supportive CLIP neighbor evidence and acceptable calibrated risk."


def _classify_with_gradcam(net, target_layer, image: Image.Image, size: int, temp: float, labels: tuple[str, ...], *, use_tta: bool = True, device=None):
    """Run forward pass (optional 4-view TTA) + Grad-CAM on the full padded center view."""
    import torch
    from torchvision import transforms as T

    norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    prep = view(image, size, remove=False, mode="adaptive")[0]
    feats: dict[str, torch.Tensor] = {}

    def fwd_hook(_, __, output):
        feats["act"] = output

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        full = norm(prep)[None].to(device)
        if use_tta:
            # Exact match to Kaggle evaluation 4-view TTA (full, hflip, 6% zoom, zoom hflip).
            dy, dx = max(1, int(round(size * 0.06))), max(1, int(round(size * 0.06)))
            zoom = torch.nn.functional.interpolate(
                full[:, :, dy : size - dy, dx : size - dx],
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )
            x = torch.cat([full, full.flip(-1), zoom, zoom.flip(-1)], dim=0)
        else:
            x = full
        with torch.inference_mode():
            logits_views = net(x).float()
            logits_mean = logits_views.mean(dim=0).cpu().numpy()
        # Compute Grad-CAM on the primary unflipped padded view (`prep`).
        with torch.enable_grad():
            out0 = net(full.detach())
            act = feats["act"]
            target_idx = int(logits_mean.argmax())
            heat = gradcam(act, out0[0, target_idx], (size, size))
    finally:
        handle.remove()

    probs = softmax_np(logits_mean[None, :], temperature=temp)[0]
    pred_idx = int(probs.argmax())
    return (
        {
            "predicted_label": labels[pred_idx],
            "confidence": float(probs[pred_idx]),
            "temperature": round(float(temp), 4),
            "probabilities": {l: float(p) for l, p in zip(labels, probs)},
            "raw_logits": [float(v) for v in logits_mean],
            "tta": bool(use_tta),
        },
        (prep, heat),
    )


class V2Pipeline:
    """Self-contained Leafy V2 inference, retrieval, OOD warning, and Grad-CAM pipeline."""

    def __init__(self, *, allow_download: bool = True):
        import torch
        from leafy.retrieval import MODEL as CLIP_MODEL, REVISION as CLIP_REV
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device = torch.device("cpu")
        self.allow_download = allow_download

        self.pair_metrics = json.loads(
            resolve_asset("pair_metrics", allow_download=allow_download).read_text(encoding="utf-8")
        )
        self.ood_cal = json.loads(
            resolve_asset("ood_calibration", allow_download=allow_download).read_text(encoding="utf-8")
        )
        self.risk_threshold = float(self.pair_metrics["risk_threshold_val"])
        self.val_trust = self.pair_metrics["val_trust"]
        self.labels = tuple(LABELS)

        self.models: dict[str, dict] = {}
        for key in V2_MODEL_KEYS:
            ckpt_path = resolve_asset(key, allow_download=allow_download)
            val_path = resolve_asset(f"val_{key}", allow_download=allow_download)
            val_info = json.loads(val_path.read_text(encoding="utf-8"))
            ck = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            cfg = ck["config"]
            labels = tuple(cfg["labels"])
            size = int(cfg.get("size", 224))
            temp = float(ck.get("temperature", val_info.get("temperature", 1.0)))
            net, _, _, target_layer = build_backbone(cfg["model"], len(labels), pretrained=False)
            net.load_state_dict(ck["model"])
            net.eval().to(self.device)
            self.models[key] = {
                "net": net,
                "target_layer": target_layer,
                "size": size,
                "temperature": temp,
                "labels": labels,
            }

        self.training = json.loads(
            resolve_asset("training_meta", allow_download=allow_download).read_text(encoding="utf-8")
        )
        vectors = np.load(
            resolve_asset("clip_train", allow_download=allow_download), allow_pickle=False
        ).astype(np.float32)
        if vectors.shape[0] != len(self.training) or vectors.shape[1] != 512:
            raise ValueError(f"Unexpected V2 CLIP matrix shape: {vectors.shape} vs {len(self.training)}")
        self.vectors = vectors
        try:
            import faiss

            self.index = faiss.IndexFlatIP(512)
            self.index.add(self.vectors)
        except Exception:
            self.index = None

        local_clip = Path("artifacts/clip")
        clip_src = local_clip if (local_clip / "pytorch_model.bin").exists() else CLIP_MODEL
        self.processor = CLIPImageProcessor.from_pretrained(clip_src, revision=CLIP_REV)
        self.clip = CLIPVisionModelWithProjection.from_pretrained(clip_src, revision=CLIP_REV).eval()
        self._masked_entry: dict | None = None

    def neighbors(self, image: Image.Image, k: int = 5) -> list[dict]:
        import torch

        with torch.inference_mode():
            pixels = self.processor(images=[image], return_tensors="pt").pixel_values
            vec = self.clip(pixel_values=pixels).image_embeds.float().numpy()
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        vec = (vec / np.maximum(norm, 1e-12)).astype(np.float32)
        if self.index is not None:
            scores, positions = self.index.search(vec, k)
            row_scores, row_pos = scores[0], positions[0]
        else:
            sims = (vec @ self.vectors.T)[0]
            top_idx = np.argsort(-sims)[:k]
            row_scores, row_pos = sims[top_idx], top_idx
        return [
            {
                "path": self.training[int(i)]["path"],
                "label": self.training[int(i)]["label"],
                "similarity": float(s),
                "repo": self.training[int(i)].get("repo", ""),
                "source_path": self.training[int(i)].get("source_path", ""),
                "source_revision": self.training[int(i)].get("source_revision", ""),
                "blob_sha": self.training[int(i)].get("blob_sha", ""),
            }
            for s, i in zip(row_scores, row_pos)
        ]

    def analyze(self, image: Image.Image, *, use_tta: bool = True) -> tuple[dict, dict]:
        first: dict[str, dict] = {}
        maps: dict[str, tuple[Image.Image, np.ndarray]] = {}
        for key in V2_MODEL_KEYS:
            m = self.models[key]
            rec, cam = _classify_with_gradcam(
                m["net"], m["target_layer"], image, m["size"], m["temperature"], m["labels"],
                use_tta=use_tta, device=self.device,
            )
            first[key] = rec
            maps[key] = cam

        hits = self.neighbors(image, k=5)
        max_sim = max((h["similarity"] for h in hits), default=0.0)

        pa = np.array([first["convnext_tiny"]["probabilities"][l] for l in self.labels], dtype=np.float64)
        pb = np.array([first["efficientnet_b3"]["probabilities"][l] for l in self.labels], dtype=np.float64)
        trust_a = self.val_trust[V2_META_NAMES["convnext_tiny"]]
        trust_b = self.val_trust[V2_META_NAMES["efficientnet_b3"]]

        det = detect_consensus_v2(pa, pb, hits, self.labels, trust_a, trust_b)
        comb = {}
        for i, l in enumerate(self.labels):
            ms = 0.5 * (pa[i] * trust_a[l]["trust"] + pb[i] * trust_b[l]["trust"])
            comb[l] = 0.8 * ms + 0.2 * det["support"][l]
        cand = max(comb, key=comb.get)
        init = first["convnext_tiny"]["predicted_label"]
        margin = float(comb[cand] - comb[init])
        revise_eligible = (cand != init) and (det["support"][cand] >= 0.60) and (margin >= 0.12)
        flagged = det["agreement"] and (det["original_status"] == "review" or det["risk_score"] >= self.risk_threshold)

        if revise_eligible and (flagged or not det["agreement"]):
            action, final = "revise", cand
        elif flagged or (not det["agreement"] and det["risk_score"] >= self.risk_threshold):
            action, final = "defer", ""
        else:
            action, final = "retain", init

        ood_th = self.ood_cal["by_model"][V2_RUN_NAMES["convnext_tiny"]]
        raw_logits = np.array(first["convnext_tiny"]["raw_logits"], dtype=np.float64)
        ood = check_ood(max_sim, raw_logits, ood_th)
        if max_sim < 0.75:
            ood["severity"] = "high"
        elif ood["is_ood"]:
            ood["severity"] = "caution"
        else:
            ood["severity"] = "none"

        decision = {
            "action": action,
            "initial": init,
            "final": final,
            "candidate": cand,
            "margin": round(margin, 5),
            "rechecked": bool(flagged or not det["agreement"]),
            "original_status": det["original_status"],
            "risk": round(det["risk_score"], 5),
            "flag_reasons": det["flag_reasons"],
            "agreement": det["agreement"],
            "convnext_tiny": first["convnext_tiny"]["predicted_label"],
            "efficientnet_b3": first["efficientnet_b3"]["predicted_label"],
        }
        evidence_out = {
            "support": det["support"],
            "support_initial": det["support_initial"],
            "entropy_norm": det["entropy_norm"],
            "js_div": det["js_div"],
            "max_sim": det["max_sim"],
            "trust": [
                trust_a[first["convnext_tiny"]["predicted_label"]]["trust"],
                trust_b[first["efficientnet_b3"]["predicted_label"]]["trust"],
            ],
        }
        result = {
            "version": "v2",
            "models": first,
            "decision": decision,
            "explanation": _explain_v2(det, action, revise_eligible),
            "neighbors": hits,
            "evidence": evidence_out,
            "ood": ood,
            "ood_thresholds": ood_th,
            "primary": "convnext_tiny",
            "risk_threshold": self.risk_threshold,
            "tta": bool(use_tta),
        }
        return result, maps

    def predict_masked_optional(self, image: Image.Image, *, use_tta: bool = True) -> dict:
        """Lazy-load optional `resnet18_6class_masked` (requires `cv2`)."""
        import torch
        from torchvision import transforms as T

        if not HAS_CV2:
            raise RuntimeError("Adaptive masked prediction requires opencv-python-headless (`cv2`).")
        if self._masked_entry is None:
            ckpt_path = resolve_asset("resnet18_masked", allow_download=self.allow_download)
            val_path = resolve_asset("val_resnet18_masked", allow_download=self.allow_download)
            val_info = json.loads(val_path.read_text(encoding="utf-8"))
            ck = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            cfg = ck["config"]
            labels = tuple(cfg["labels"])
            size = int(cfg.get("size", 224))
            temp = float(ck.get("temperature", val_info.get("temperature", 1.0)))
            net, _, _, _ = build_backbone(cfg["model"], len(labels), pretrained=False)
            net.load_state_dict(ck["model"])
            net.eval().to(self.device)
            self._masked_entry = {"net": net, "size": size, "temperature": temp, "labels": labels}

        m = self._masked_entry
        prep, applied = view(image, m["size"], remove=True, mode="adaptive")
        views = tta_views(prep, m["size"]) if use_tta else [prep]
        norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        x = torch.stack([norm(v) for v in views]).to(self.device)
        with torch.inference_mode():
            logits = m["net"](x).float().mean(dim=0).cpu().numpy()
        probs = softmax_np(logits[None, :], temperature=m["temperature"])[0]
        idx = int(probs.argmax())
        return {
            "model": "6class_resnet18_masked",
            "predicted_label": m["labels"][idx],
            "confidence": float(probs[idx]),
            "temperature": round(float(m["temperature"]), 4),
            "probabilities": {l: float(p) for l, p in zip(m["labels"], probs)},
            "mask_applied": bool(applied),
            "tta": bool(use_tta),
        }
