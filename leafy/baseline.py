"""Train a small classifier on frozen ImageNet embeddings and evaluate it."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from joblib import dump
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from leafy import LABELS


class LeafImages(Dataset):
    def __init__(self, root, records, transform):
        self.root = root
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        with Image.open(self.root / self.records[index]["path"]) as image:
            return self.transform(ImageOps.exif_transpose(image).convert("RGB"))


def make_encoder(name):
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        encoder = models.efficientnet_b0(weights=weights)
        encoder.classifier = nn.Identity()
    elif name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        encoder = models.resnet18(weights=weights)
        encoder.fc = nn.Identity()
    else:
        raise ValueError(f"Unknown feature extractor: {name}")
    return encoder.eval(), weights.transforms()


def embeddings(root, records, model_name, batch_size, device):
    model, transform = make_encoder(model_name)
    loader = DataLoader(LeafImages(root, records, transform), batch_size=batch_size)
    model.to(device)
    batches = []
    with torch.inference_mode():
        for index, images in enumerate(loader, start=1):
            batches.append(model(images.to(device)).cpu().numpy())
            if index % 10 == 0:
                print(f"{model_name}: encoded {min(index * batch_size, len(records))}/{len(records)}", flush=True)
    return np.concatenate(batches)


def evaluate(features, records, labels, output, seed):
    truth = np.array([row["label"] for row in records])
    splits = np.array([row["split"] for row in records])
    included = np.isin(truth, labels)
    train = (splits == "train") & included
    if set(truth[train]) != set(labels):
        raise ValueError("All target labels must be present in the training split.")
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
    )
    classifier.fit(features[train], truth[train])
    metrics = {}
    predictions = []
    for split in ("validation", "test"):
        mask = (splits == split) & included
        predicted = classifier.predict(features[mask])
        probabilities = classifier.predict_proba(features[mask])
        metrics[split] = {
            "samples": int(mask.sum()),
            "accuracy": accuracy_score(truth[mask], predicted),
            "macro_f1": f1_score(truth[mask], predicted, labels=labels, average="macro", zero_division=0),
            "per_class": classification_report(truth[mask], predicted, labels=labels, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(truth[mask], predicted, labels=labels).tolist(),
        }
        if len(labels) == len(LABELS):
            shared = np.isin(truth[mask], LABELS[:4])
            metrics[split]["accuracy_on_original_labels"] = accuracy_score(truth[mask][shared], predicted[shared])
        for index, label, probabilities_row in zip(np.flatnonzero(mask), predicted, probabilities):
            predictions.append({
                "path": records[index]["path"],
                "split": split,
                "true_label": truth[index],
                "predicted_label": label,
                "confidence": float(probabilities_row.max()),
                "probabilities": json.dumps(dict(zip(classifier.classes_, map(float, probabilities_row)))),
            })
    output.mkdir(parents=True, exist_ok=True)
    dump(classifier, output / "classifier.joblib")
    (output / "metrics.json").write_text(json.dumps({"labels": labels, **metrics}, indent=2), encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(f"{output}: test macro-F1 {metrics['test']['macro_f1']:.3f}")


def run(root, manifest, output, model_name, batch_size, seed):
    with manifest.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    if not records:
        raise ValueError("The dataset manifest is empty.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} with {model_name}", flush=True)
    # Frozen embeddings are safe to compute once for all splits since they are
    # never fitted to these images. The classifier is fitted only on train.
    features = embeddings(root, records, model_name, batch_size, device)
    evaluate(features, records, LABELS[:4], output / model_name / "four_class", seed)
    evaluate(features, records, LABELS, output / model_name / "six_class", seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/appleleaf9"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/baselines"))
    parser.add_argument("--model", choices=("efficientnet_b0", "resnet18"), default="efficientnet_b0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.root, args.manifest, args.output, args.model, args.batch_size, args.seed)
