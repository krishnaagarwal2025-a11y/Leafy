"""Match V2 single-model predictions against the corresponding V1 test rows."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile

from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.train import ROOT, checked_rows


def compare():
    target = Path("experiments/v2")
    if checked_rows() != records(target / "manifest.csv"):
        raise ValueError("This report is only for the published V2 cohort")
    digest = hashlib.sha256((ROOT / "manifest.csv").read_bytes()).hexdigest()
    summary = []
    for model in ("resnet18", "efficientnet_b0"):
        run = Path("artifacts/v2") / digest[:12] / model
        v1 = Path("results/artifacts/baselines") / model / "six_class"
        old = records(v1 / "predictions.csv")
        history = records(run / "history.csv")
        best = max(history, key=lambda r: float(r["val_macro_f1"]))
        files = ["history.csv"]
        for split in ("validation", "test"):
            source = {r["path"]: r for r in old if r["split"] == split}
            pred = records(run / f"{split}.csv")
            if len(pred) != 90 or {r["path"] for r in pred} != set(source):
                raise ValueError("Held-out image mismatch")
            for row in pred:
                if row["true_label"] != source[row["path"]]["true_label"]:
                    raise ValueError("Held-out label mismatch")
            scores = json.loads((run / f"{split}.json").read_text())
            if (
                split == "validation"
                and abs(scores["macro avg"]["f1-score"] - float(best["val_macro_f1"]))
                > 1e-9
            ):
                raise ValueError("Incorrect validation checkpoint")
            files.extend([f"{split}.csv", f"{split}.json"])
            for label in ("all", *LABELS):
                subset = [r for r in pred if label == "all" or r["true_label"] == label]
                previous = [
                    source[r["path"]]["predicted_label"] == r["true_label"]
                    for r in subset
                ]
                current = [r["predicted_label"] == r["true_label"] for r in subset]
                if (
                    label == "all"
                    and abs(sum(current) / len(subset) - scores["accuracy"]) > 1e-9
                ):
                    raise ValueError("Predictions disagree with metrics")
                summary.append(
                    {
                        "model": model,
                        "epoch": best["epoch"],
                        "split": split,
                        "label": label,
                        "n": len(subset),
                        "v1_correct": sum(previous),
                        "v2_correct": sum(current),
                        "fixed": sum(b and not a for a, b in zip(previous, current)),
                        "lost": sum(a and not b for a, b in zip(previous, current)),
                    }
                )
        dest = target / model
        dest.mkdir(exist_ok=True)
        for name in files:
            copyfile(run / name, dest / name)
    write(target / "paired.csv", summary)


if __name__ == "__main__":
    compare()
