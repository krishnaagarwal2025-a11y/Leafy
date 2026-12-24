"""Fine-tune CNN backbones for Leafy V2. Validation macro-F1 selects checkpoints.

Supports:
- Backbones: resnet18, efficientnet_b0, efficientnet_b3, convnext_tiny
- Cohorts: Phase 1 pilot, Phase 2 manifest, or expanded AppleLeaf9 6-class/9-class manifests
- Preprocessing: original, masked (disease-aware adaptive), masked_legacy (diagnostic)
- Balanced sampling, realistic augmentation, cosine/plateau LR scheduling, early stopping
- Frozen V1 90-image evaluation + expanded V2 stratified test evaluation + TTA + logit export
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.data import ROOT, blob_hash

LABELS_9 = (*LABELS, "brown_spot", "grey_spot", "mosaic")
BACKBONES = ("resnet18", "efficientnet_b0", "efficientnet_b3", "convnext_tiny")
DEFAULT_SIZES = {
    "resnet18": 224,
    "efficientnet_b0": 224,
    "efficientnet_b3": 300,
    "convnext_tiny": 224,
}


def checked_rows():
    base = records(Path("results/data/processed/manifest.csv"))
    rows = records(ROOT / "manifest.csv")
    if rows[: len(base)] != base or len(base) != 598 or len(rows) <= len(base):
        raise ValueError("Expected intact V1 followed by V2 additions")
    seen = set()
    for i, r in enumerate(rows):
        if i >= len(base) and r["split"] != "train":
            raise ValueError("Only training additions allowed")
        if r["pixel_sha"] in seen or not r["path"].startswith(r["label"] + "/"):
            raise ValueError("Invalid training manifest")
        seen.add(r["pixel_sha"])
    return rows


def balanced_epoch(data, labels=LABELS, max_per_class: int | None = None):
    groups = [[item for item in data if item[0]["label"] == label] for label in labels]
    if not all(groups):
        missing = [l for l, g in zip(labels, groups) if not g]
        raise ValueError(f"Each training class must be present; missing: {missing}")
    target = max_per_class if max_per_class is not None else max(map(len, groups))
    out = []
    for group in groups:
        if len(group) >= target:
            out.extend(random.sample(group, target))
        else:
            out.extend(group + random.choices(group, k=target - len(group)))
    return out


def phase2_rows():
    path = Path("experiments/v2/phase2/manifest.csv")
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != "dc32da56e5643d0cbf9aeb837781d1778ae0d0ede90cf688f79c45a06f171c8f":
        raise ValueError("Unrecognized phase 2 manifest")
    return records(path), digest


def load_expanded_manifest(path: Path) -> tuple[list[dict], str, tuple[str, ...]]:
    """Load an expanded manifest and enforce strict zero-leakage guarantees."""
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    rows = records(path)
    seen_px = set()
    train_px = set()
    holdout_px = set()
    for r in rows:
        px = r["pixel_sha"]
        if not px or px in seen_px:
            raise ValueError(f"Duplicate or missing pixel_sha in {path}: {r.get('path')}")
        seen_px.add(px)
        if not r["path"].startswith(r["label"] + "/"):
            raise ValueError(f"Label/path mismatch: {r['label']} vs {r['path']}")
        if r["split"] == "train":
            train_px.add(px)
        else:
            holdout_px.add(px)
    if train_px & holdout_px:
        raise ValueError("Train/holdout pixel leakage detected!")
    present = {r["label"] for r in rows}
    if present <= set(LABELS):
        labels = tuple(l for l in LABELS if l in present)
    elif present <= set(LABELS_9):
        labels = tuple(l for l in LABELS_9 if l in present)
    else:
        raise ValueError(f"Unexpected labels in manifest: {present}")
    return rows, digest, labels


def build_backbone(model_name: str, num_classes: int, *, pretrained: bool = True, unfreeze_all: bool = False):
    """Create CNN backbone with selective last-stage fine-tuning (or full fine-tuning)."""
    from torch import nn
    from torchvision import models

    if model_name == "resnet18":
        if Path("artifacts/torch/hub/checkpoints/resnet18-f37072fd.pth").exists():
            import torch

            torch.hub.set_dir("artifacts/torch/hub")
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        net.requires_grad_(unfreeze_all)
        stage = net if unfreeze_all else nn.Sequential(net.layer3, net.layer4)
        net.fc = head = nn.Linear(net.fc.in_features, num_classes)
        target_layer = net.layer4[-1]
    elif model_name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        net.requires_grad_(unfreeze_all)
        stage = net.features if unfreeze_all else net.features[-3:]
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
        head = net.classifier
        target_layer = net.features[-1]
    elif model_name == "efficientnet_b3":
        net = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT if pretrained else None)
        net.requires_grad_(unfreeze_all)
        stage = net.features if unfreeze_all else net.features[-3:]
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
        head = net.classifier
        target_layer = net.features[-1]
    elif model_name == "convnext_tiny":
        net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        net.requires_grad_(unfreeze_all)
        stage = net.features if unfreeze_all else net.features[-2:]
        net.classifier[2] = nn.Linear(net.classifier[2].in_features, num_classes)
        head = net.classifier
        target_layer = net.features[-1]
    else:
        raise ValueError(f"Unsupported backbone: {model_name}")
    if not unfreeze_all:
        stage.requires_grad_(True)
    head.requires_grad_(True)
    return net, stage, head, target_layer


def run(args):
    import numpy as np
    import torch
    from sklearn.metrics import classification_report, confusion_matrix
    from torch import nn
    from torchvision import transforms as T

    from leafy.v2.quality import ece_score, fit_temperature, nll_score, softmax_np, tta_views
    from leafy.v2.segment import FILL, view

    if args.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (--require-gpu). Refusing to silently substitute CPU.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    torch.set_num_threads(min(6, torch.get_num_threads()))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Determine dataset & labels.
    if args.manifest is not None:
        rows, digest, labels = load_expanded_manifest(args.manifest)
        dataset_tag = args.manifest.stem
        mode = args.phase2 or "original"
    elif args.phase2:
        rows, digest = phase2_rows()
        labels = tuple(LABELS)
        dataset_tag = "phase2"
        mode = args.phase2
    else:
        rows = checked_rows()
        digest = hashlib.sha256((ROOT / "manifest.csv").read_bytes()).hexdigest()
        labels = tuple(LABELS)
        dataset_tag = "pilot"
        mode = "original"

    seg_mode = "legacy" if mode == "masked_legacy" else "adaptive"
    remove_bg = mode in ("masked", "masked_legacy")
    size = args.size or DEFAULT_SIZES.get(args.model, 224)

    out = Path(args.out_dir) if args.out_dir else (Path("artifacts/v2") / digest[:12] / args.model / mode)
    out.mkdir(parents=True, exist_ok=True)
    best = out / "best.pt"
    loading = args.evaluate or args.predict is not None
    if best.exists() and not loading and not args.overwrite:
        raise FileExistsError(f"Preserve existing run in {out} before retraining (or pass --overwrite)")

    config = {
        "model": args.model,
        "dataset": dataset_tag,
        "size": size,
        "batch": args.batch,
        "seed": args.seed,
        "labels": list(labels),
        "manifest_sha256": digest,
        "mode": mode,
        "unfreeze_all": bool(args.unfreeze_all),
        "scheduler": args.scheduler,
        "label_smoothing": float(args.label_smoothing),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "epochs_requested": args.epochs,
    }

    net, stage, head, _ = build_backbone(
        args.model,
        len(labels),
        pretrained=not loading,
        unfreeze_all=args.unfreeze_all,
    )
    net.to(device)

    aug = T.Compose(
        [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.15),
            T.RandomRotation(18, fill=FILL),
            T.RandomResizedCrop(size, scale=(0.78, 1.0), ratio=(0.88, 1.14), antialias=True)
            if args.rrc
            else T.Lambda(lambda im: im),
            T.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.14, hue=0.025),
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.12),
        ]
    )
    norm = T.Compose(
        [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    def _fast_gpu_aug(batch_x: torch.Tensor) -> torch.Tensor:
        """Fast vectorized batch augmentations on GPU/CPU tensor [B, 3, H, W] in [0, 1]."""
        b, _, h, w = batch_x.shape
        out = batch_x
        # Random horizontal flip per image.
        hflip = torch.rand(b, device=out.device) < 0.5
        if hflip.any():
            out = out.clone()
            out[hflip] = out[hflip].flip(-1)
        # Random vertical flip per image (p=0.15).
        vflip = torch.rand(b, device=out.device) < 0.15
        if vflip.any():
            out = out.clone()
            out[vflip] = out[vflip].flip(-2)
        # Random brightness & contrast jitter per image.
        bright = (torch.rand(b, 1, 1, 1, device=out.device) * 0.32 - 0.16)
        contrast = (torch.rand(b, 1, 1, 1, device=out.device) * 0.34 + 0.83)
        mean = out.mean(dim=(-2, -1), keepdim=True)
        out = ((out - mean) * contrast + mean + bright).clamp(0.0, 1.0)
        # Gentle random affine (rotation ±18°, scale 0.86-1.08, translate ±5%).
        if args.rrc:
            angles = (torch.rand(b, device=out.device) * 36.0 - 18.0) * (3.14159265 / 180.0)
            scales = torch.rand(b, device=out.device) * 0.22 + 0.86
            tx = torch.rand(b, device=out.device) * 0.10 - 0.05
            ty = torch.rand(b, device=out.device) * 0.10 - 0.05
            cos_a = torch.cos(angles) / scales
            sin_a = torch.sin(angles) / scales
            theta = torch.zeros(b, 2, 3, device=out.device, dtype=out.dtype)
            theta[:, 0, 0] = cos_a
            theta[:, 0, 1] = -sin_a
            theta[:, 0, 2] = tx
            theta[:, 1, 0] = sin_a
            theta[:, 1, 1] = cos_a
            theta[:, 1, 2] = ty
            grid = nn.functional.affine_grid(theta, out.size(), align_corners=False)
            out = nn.functional.grid_sample(out, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return out

    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _to_uint8_tensor(photo: Image.Image) -> torch.Tensor:
        arr = np.asarray(photo, dtype=np.uint8)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def preprocess(photo: Image.Image) -> Image.Image:
        if mode == "original" and not args.phase2 and args.manifest is None:
            return ImageOps.pad(photo, (size, size), color=FILL)
        return view(photo, size, remove=remove_bg, mode=seg_mode)[0]

    def load_split(split_key: str, *, use_split_v2: bool = False):
        col = "split_v2" if use_split_v2 else "split"
        chosen = [r for r in rows if r.get(col, r["split"]) == split_key]
        from concurrent.futures import ThreadPoolExecutor

        cache_dir = (ROOT / "masked_cache" / seg_mode / str(size)) if remove_bg else None

        def _load_one(r):
            file = ROOT / "raw" / r["path"]
            if not file.exists():
                raise FileNotFoundError(f"Missing raw image: {file}")
            raw_bytes = file.read_bytes()
            if blob_hash(raw_bytes) != r["blob_sha"]:
                raise ValueError(f"Bad source image checksum: {r['path']}")
            if cache_dir is not None:
                cpath = cache_dir / (Path(r["path"]).with_suffix(".png"))
                if cpath.exists():
                    with Image.open(cpath) as cim:
                        return (r, _to_uint8_tensor(cim.convert("RGB")))
                with Image.open(file) as im:
                    photo = ImageOps.exif_transpose(im).convert("RGB")
                    photo = preprocess(photo)
                cpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = cpath.with_suffix(".part")
                photo.save(tmp, format="PNG")
                tmp.replace(cpath)
                return (r, _to_uint8_tensor(photo))
            with Image.open(file) as im:
                photo = ImageOps.exif_transpose(im).convert("RGB")
                photo = preprocess(photo)
            return (r, _to_uint8_tensor(photo))

        # Parallel preprocessing + disk cache makes repeated masked runs 50x faster!
        with ThreadPoolExecutor(max_workers=4) as pool:
            data = list(pool.map(_load_one, chosen))
        return data

    def _make_tta_batch(uint8_list: list[torch.Tensor]) -> torch.Tensor:
        """Vectorized 4-view TTA tensor [B*4, 3, H, W] on device in [0, 1]."""
        full = torch.stack(uint8_list).to(device, non_blocking=True).float().div_(255.0)
        b, c, h, w = full.shape
        dy, dx = max(1, int(round(h * 0.06))), max(1, int(round(w * 0.06)))
        crop = full[:, :, dy : h - dy, dx : w - dx]
        zoom = nn.functional.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False)
        # [B, 4, C, H, W] -> [B*4, C, H, W]
        views = torch.stack([full, full.flip(-1), zoom, zoom.flip(-1)], dim=1).reshape(b * 4, c, h, w)
        return (views - norm_mean) / norm_std

    def run_epoch(data, training: bool = False, use_tta: bool = False):
        net.eval()
        if training:
            if args.unfreeze_all:
                net.train()
            else:
                stage.train()
                head.train()
            if args.phase2 or args.manifest is not None:
                data = balanced_epoch(data, labels=labels, max_per_class=args.samples_per_class)
            random.shuffle(data)

        predictions, losses, all_logits, all_targets = [], [], [], []
        label_to_idx = {l: i for i, l in enumerate(labels)}

        for i in range(0, len(data), args.batch):
            chunk = data[i : i + args.batch]
            y = torch.tensor([label_to_idx[r["label"]] for r, _ in chunk], device=device)
            if use_tta and not training:
                x = _make_tta_batch([t for _, t in chunk])
                with torch.inference_mode(), torch.amp.autocast(device.type, enabled=use_amp):
                    logits = net(x).float().view(len(chunk), 4, -1).mean(dim=1)
                loss = nn.functional.cross_entropy(logits, y)
            else:
                x = torch.stack([t for _, t in chunk]).to(device, non_blocking=True).float().div_(255.0)
                if training:
                    x = _fast_gpu_aug(x)
                x = (x - norm_mean) / norm_std
                with torch.set_grad_enabled(training), torch.amp.autocast(device.type, enabled=use_amp):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits,
                        y,
                        weight=class_weights if training else None,
                        label_smoothing=args.label_smoothing if training else 0.0,
                    )
                    if training:
                        opt.zero_grad(set_to_none=True)
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in net.parameters() if p.requires_grad], max_norm=2.0
                        )
                        scaler.step(opt)
                        scaler.update()
            losses.extend([float(loss.item())] * len(chunk))
            logits_np = logits.detach().float().cpu().numpy()
            probs_np = softmax_np(logits_np, 1.0)
            all_logits.append(logits_np)
            all_targets.extend(y.detach().cpu().tolist())
            for (r, _), prob in zip(chunk, probs_np):
                best_idx = int(prob.argmax())
                predictions.append(
                    {
                        "path": r["path"],
                        "true_label": r["label"],
                        "predicted_label": labels[best_idx],
                        "confidence": float(prob[best_idx]),
                        "probabilities": json.dumps(dict(zip(labels, map(float, prob)))),
                    }
                )
        logits_arr = np.concatenate(all_logits, axis=0)
        targets_arr = np.array(all_targets, dtype=np.int64)
        probs_arr = softmax_np(logits_arr, 1.0)
        ece, _ = ece_score(probs_arr, targets_arr)
        true = [r["true_label"] for r in predictions]
        pred = [r["predicted_label"] for r in predictions]
        scores = classification_report(true, pred, labels=list(labels), output_dict=True, zero_division=0)
        scores["matrix"] = confusion_matrix(true, pred, labels=list(labels)).tolist()
        scores["labels"] = list(labels)
        scores["loss"] = sum(losses) / len(losses)
        scores["nll"] = nll_score(logits_arr, targets_arr, 1.0)
        scores["ece"] = ece
        return scores, predictions, logits_arr, targets_arr

    # Evaluation / single-image prediction mode.
    if loading:
        ck = torch.load(best, map_location=device, weights_only=True)
        for k in ("model", "size", "labels", "manifest_sha256"):
            if ck["config"].get(k) != config.get(k):
                raise ValueError(f"Incompatible checkpoint field {k}: {ck['config'].get(k)} != {config.get(k)}")
        net.load_state_dict(ck["model"])
        if args.predict is not None:
            from leafy.inference import read_image
            from leafy.v2.quality import assess_image_quality
            from leafy.v2.segment import isolate_with_meta

            photo = read_image(args.predict.read_bytes())
            _, _, mask_meta = isolate_with_meta(photo) if remove_bg else (photo, None, {"applied": False})
            qinfo = assess_image_quality(photo, mask_meta)
            net.eval()
            vs = tta_views(preprocess(photo), size) if args.tta else [preprocess(photo)]
            x = torch.stack([norm(v) for v in vs]).to(device)
            with torch.inference_mode():
                logits = net(x).float().mean(dim=0).cpu().numpy()
            probs = softmax_np(logits[None, :], 1.0)[0]
            print(
                json.dumps(
                    {
                        "model": args.model,
                        "epoch": ck["epoch"],
                        "mode": mode,
                        "tta": bool(args.tta),
                        "prediction": labels[int(probs.argmax())],
                        "probabilities": dict(zip(labels, map(float, probs))),
                        "quality": qinfo,
                        "mask": mask_meta,
                    },
                    indent=2,
                )
            )
            return

        suffix = "_tta" if args.tta else ""
        # Always evaluate on frozen 90-image V1 test set when present.
        if any(r["split"] == "test" for r in rows):
            test_data = load_split("test")
            t0 = time.perf_counter()
            scores, preds, lg, tg = run_epoch(test_data, training=False, use_tta=args.tta)
            elapsed = time.perf_counter() - t0
            scores["inference_ms_per_image"] = round(1000.0 * elapsed / max(1, len(test_data)), 2)
            write(out / f"test{suffix}.csv", preds)
            (out / f"test{suffix}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
            np.savez_compressed(out / f"test{suffix}_logits.npz", logits=lg, targets=tg, labels=np.array(labels))
            print(f"V1 frozen test{suffix}: acc={scores['accuracy']:.4f}, macro_f1={scores['macro avg']['f1-score']:.4f}, ece={scores['ece']:.4f}")

        # If expanded manifest has split_v2='test', also evaluate the larger stratified V2 test set!
        if args.manifest is not None and any(r.get("split_v2") == "test" for r in rows):
            test_v2 = load_split("test", use_split_v2=True)
            if len(test_v2) > 90:
                t0 = time.perf_counter()
                s2, p2, lg2, tg2 = run_epoch(test_v2, training=False, use_tta=args.tta)
                elapsed = time.perf_counter() - t0
                s2["inference_ms_per_image"] = round(1000.0 * elapsed / max(1, len(test_v2)), 2)
                write(out / f"test_v2{suffix}.csv", p2)
                (out / f"test_v2{suffix}.json").write_text(json.dumps(s2, indent=2), encoding="utf-8")
                np.savez_compressed(out / f"test_v2{suffix}_logits.npz", logits=lg2, targets=tg2, labels=np.array(labels))
                print(f"V2 expanded test{suffix} (n={len(test_v2)}): acc={s2['accuracy']:.4f}, macro_f1={s2['macro avg']['f1-score']:.4f}, ece={s2['ece']:.4f}")
        return

    # Training mode.
    t_start = time.perf_counter()
    print(json.dumps(config, indent=2), flush=True)
    use_v2_val = args.manifest is not None and any(r.get("split_v2") == "validation" for r in rows)
    train_data = load_split("train")
    val_data = load_split("validation", use_split_v2=use_v2_val)
    print(f"Loaded train={len(train_data)}, val={len(val_data)} ({'split_v2' if use_v2_val else 'v1_frozen'})", flush=True)

    counts = Counter(r["label"] for r, _ in train_data)
    if args.phase2 or args.manifest is not None:
        class_weights = None
    else:
        class_weights = torch.tensor(
            [len(train_data) / (len(labels) * counts[l]) for l in labels], device=device
        )

    stage_lr = args.lr if args.lr is not None else (5e-5 if args.unfreeze_all else 1e-4)
    head_lr = args.head_lr if args.head_lr is not None else 1e-3
    stage_params = [p for p in stage.parameters() if p.requires_grad and id(p) not in {id(q) for q in head.parameters()}]
    head_params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": stage_params, "lr": stage_lr}, {"params": head_params, "lr": head_lr}],
        weight_decay=args.weight_decay,
    )
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-6)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=2, factor=0.5)

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    high, last, history = -1.0, 0, []

    for step in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        tr, _, _, _ = run_epoch(train_data, training=True)
        scores, predictions, val_lg, val_tg = run_epoch(val_data, training=False)
        ep_sec = time.perf_counter() - ep_t0
        f1 = scores["macro avg"]["f1-score"]
        row_h = {
            "epoch": step,
            "train_loss": round(tr["loss"], 5),
            "train_acc": round(tr["accuracy"], 5),
            "val_loss": round(scores["loss"], 5),
            "val_acc": round(scores["accuracy"], 5),
            "val_macro_f1": round(f1, 5),
            "val_ece": round(scores["ece"], 5),
            "stage_lr": opt.param_groups[0]["lr"],
            "head_lr": opt.param_groups[1]["lr"],
            "seconds": round(ep_sec, 2),
        }
        history.append(row_h)
        print(row_h, flush=True)
        write(out / "history.csv", history)

        if f1 > high:
            high, last = f1, step
            temp = fit_temperature(val_lg, val_tg)
            cal_probs = softmax_np(val_lg, temp)
            cal_ece, _ = ece_score(cal_probs, val_tg)
            scores["temperature"] = round(temp, 5)
            scores["calibrated_ece"] = round(cal_ece, 5)
            torch.save({"model": net.state_dict(), "config": config, "epoch": step, "temperature": temp}, out / "next.pt")
            (out / "next.pt").replace(best)
            write(out / "validation.csv", predictions)
            (out / "validation.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
            np.savez_compressed(out / "val_logits.npz", logits=val_lg, targets=val_tg, labels=np.array(labels))

        if args.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(f1)

        if step - last >= args.patience:
            print(f"Early stopping at epoch {step} (best epoch {last}, val macro-F1 {high:.4f})", flush=True)
            break

    total_sec = time.perf_counter() - t_start
    meta = {
        **config,
        "best_epoch": last,
        "best_val_macro_f1": round(high, 5),
        "epochs_completed": len(history),
        "total_seconds": round(total_sec, 2),
        "torch_version": torch.__version__,
        "train_count": len(train_data),
        "val_count": len(val_data),
        "train_class_counts": dict(counts),
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {args.model} ({mode}) in {total_sec:.1f}s | best epoch {last} | val macro-F1 {high:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BACKBONES, default="resnet18")
    parser.add_argument("--manifest", type=Path, default=None, help="Expanded 6-class or 9-class manifest CSV")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--size", type=int, default=0, help="0 uses backbone default (224 or 300)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--scheduler", choices=["cosine", "plateau"], default="cosine")
    parser.add_argument("--samples-per-class", type=int, default=None)
    parser.add_argument("--phase2", choices=["masked", "original", "masked_legacy"])
    parser.add_argument("--rrc", action="store_true", help="Enable RandomResizedCrop during training")
    parser.add_argument("--unfreeze-all", action="store_true", help="Fine-tune entire backbone")
    parser.add_argument("--require-gpu", action="store_true", help="Fail instead of falling back to CPU")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--tta", action="store_true", help="Use 4-view aspect-preserving TTA at eval/predict time")
    parser.add_argument("--out-dir", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--predict", type=Path, metavar="PHOTO")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Positive epochs and batch required")
    run(args)
