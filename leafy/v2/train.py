"""Fine-tune the last CNN stage on V2. Validation selects checkpoints."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.data import ROOT, blob_hash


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


def balanced_epoch(data):
    groups = [[item for item in data if item[0]["label"] == label] for label in LABELS]
    if not all(groups):
        raise ValueError("Each training class must be present")
    n = max(map(len, groups))
    return [item for group in groups for item in group + random.choices(group, k=n-len(group))]


def phase2_rows():
    path = Path("experiments/v2/phase2/manifest.csv")
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != "dc32da56e5643d0cbf9aeb837781d1778ae0d0ede90cf688f79c45a06f171c8f":
        raise ValueError("Unrecognized phase 2 manifest")
    return records(path), digest


def run(args):
    import numpy as np
    import torch
    from sklearn.metrics import classification_report, confusion_matrix
    from torch import nn
    from torchvision import models
    from torchvision import transforms as T

    phase2 = bool(args.phase2)
    if phase2:
        from leafy.v2.segment import view
        rows, digest = phase2_rows()
    else:
        rows = checked_rows()
        digest = hashlib.sha256((ROOT / "manifest.csv").read_bytes()).hexdigest()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    out = Path("artifacts/v2") / digest[:12] / args.model
    if phase2:
        out /= args.phase2
    out.mkdir(parents=True, exist_ok=True)
    best = out / "best.pt"
    config = {
        "model": args.model,
        "size": args.size,
        "batch": args.batch,
        "seed": 42,
        "labels": list(LABELS),
        "manifest_sha256": digest,
    }
    loading = args.evaluate or args.predict is not None
    if phase2:
        config.update(phase2=args.phase2, device=str(device), epochs=args.epochs)
    if best.exists() and not loading:
        raise FileExistsError(f"Preserve existing run in {out} before retraining")
    if args.model == "resnet18":
        if Path("artifacts/torch/hub/checkpoints/resnet18-f37072fd.pth").exists():
            torch.hub.set_dir("artifacts/torch/hub")
        net = models.resnet18(
            weights=None if loading else models.ResNet18_Weights.DEFAULT
        )
        net.requires_grad_(False)
        stage = net.layer4
        net.fc = head = nn.Linear(net.fc.in_features, len(LABELS))
    else:
        net = models.efficientnet_b0(
            weights=None if loading else models.EfficientNet_B0_Weights.DEFAULT
        )
        net.requires_grad_(False)
        stage = net.features[-2:]
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(LABELS))
        head = net.classifier
    stage.requires_grad_(True)
    net.to(device)
    aug = T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.RandomRotation(15, fill=(124, 116, 104)),
            T.ColorJitter(0.15, 0.15, 0.12, 0.02),
        ]
    )
    norm = T.Compose(
        [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    def pad(photo):
        if phase2:
            return view(photo, args.size, remove=args.phase2=="masked")[0]
        return ImageOps.pad(photo, (args.size, args.size), color=(124, 116, 104))

    def samples(split):
        data = []
        for r in rows:
            if r["split"] != split:
                continue
            file = ROOT / "raw" / r["path"]
            if blob_hash(file.read_bytes()) != r["blob_sha"]:
                raise ValueError("Bad source image")
            with Image.open(file) as im:
                photo = ImageOps.exif_transpose(im).convert("RGB")
                photo = pad(photo)
            data.append((r, photo))
        return data

    def epoch(data, training=False):
        net.eval()
        if training:
            stage.train()
            head.train()
            if phase2:
                data = balanced_epoch(data)
            random.shuffle(data)
        predictions, losses = [], []
        for i in range(0, len(data), args.batch):
            chunk = data[i : i + args.batch]
            x = torch.stack([norm(aug(im) if training else im) for _, im in chunk]).to(
                device
            )
            y = torch.tensor(
                [LABELS.index(r["label"]) for r, _ in chunk], device=device
            )
            with torch.set_grad_enabled(training):
                logits = net(x)
                loss = nn.functional.cross_entropy(
                    logits, y, weight=weights if training else None
                )
                if training:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            losses.extend([loss.item()] * len(chunk))
            for (r, _), prob in zip(chunk, logits.detach().softmax(1).tolist()):
                predictions.append(
                    {
                        "path": r["path"],
                        "true_label": r["label"],
                        "predicted_label": LABELS[prob.index(max(prob))],
                        "confidence": max(prob),
                        "probabilities": json.dumps(dict(zip(LABELS, prob))),
                    }
                )
        true = [r["true_label"] for r in predictions]
        pred = [r["predicted_label"] for r in predictions]
        scores = classification_report(
            true, pred, labels=list(LABELS), output_dict=True, zero_division=0
        )
        scores["matrix"] = confusion_matrix(true, pred, labels=list(LABELS)).tolist()
        scores["loss"] = sum(losses) / len(losses)
        return scores, predictions

    if loading:
        ck = torch.load(best, map_location=device, weights_only=True)
        if any(ck["config"].get(k) != value for k,value in config.items()
               if k not in ("device", "epochs", "batch")):
            raise ValueError("Incompatible checkpoint")
        net.load_state_dict(ck["model"])
        if args.predict is not None:
            from leafy.inference import read_image

            photo = read_image(args.predict.read_bytes())
            net.eval()
            with torch.inference_mode():
                scores = net(norm(pad(photo))[None].to(device)).softmax(1)[0].tolist()
            print(
                json.dumps(
                    {
                        "model": args.model,
                        "epoch": ck["epoch"],
                        "prediction": LABELS[scores.index(max(scores))],
                        "probabilities": dict(zip(LABELS, scores)),
                    },
                    indent=2,
                )
            )
            return
        scores, predictions = epoch(samples("test"))
        write(out / "test.csv", predictions)
        (out / "test.json").write_text(json.dumps(scores, indent=2))
        print(scores["accuracy"])
        return

    print(config, device, out, flush=True)
    train, val = samples("train"), samples("validation")
    counts = Counter(r["label"] for r, _ in train)
    weights = torch.tensor(
        [len(train) / (6 * counts[l]) for l in LABELS], device=device
    )
    if phase2:
        weights = None
    opt = torch.optim.AdamW(
        [
            {"params": stage.parameters(), "lr": 0.0001},
            {"params": head.parameters(), "lr": 0.001},
        ],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=1)
    high, history = -1, []
    for step in range(1, args.epochs + 1):
        tr, _ = epoch(train, True)
        scores, predictions = epoch(val)
        f1 = scores["macro avg"]["f1-score"]
        history.append(
            {
                "epoch": step,
                "train_loss": tr["loss"],
                "train_acc": tr["accuracy"],
                "val_loss": scores["loss"],
                "val_acc": scores["accuracy"],
                "val_macro_f1": f1,
                "stage_lr": opt.param_groups[0]["lr"],
            }
        )
        print(history[-1], flush=True)
        write(out / "history.csv", history)
        if f1 > high:
            high, last = f1, step
            torch.save(
                {"model": net.state_dict(), "config": config, "epoch": step},
                out / "next.pt",
            )
            (out / "next.pt").replace(best)
            write(out / "validation.csv", predictions)
            (out / "validation.json").write_text(json.dumps(scores, indent=2))
        scheduler.step(f1)
        if step - last >= 3:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["resnet18", "efficientnet_b0"], default="resnet18"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--phase2", choices=["masked","original"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--predict", type=Path, metavar="PHOTO")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.size) < 1:
        parser.error("Positive sizes required")
    run(args)
