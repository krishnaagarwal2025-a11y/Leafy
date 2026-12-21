"""Estimate how reliable each model is when it predicts a particular class."""

import argparse
import csv
import json
from pathlib import Path

from leafy import LABELS


def trust_profile(predictions):
    counts = {label: {"correct": 0, "predicted": 0} for label in LABELS}
    for row in predictions:
        if row["split"] != "validation":
            continue
        label = row["predicted_label"]
        counts[label]["predicted"] += 1
        counts[label]["correct"] += int(label == row["true_label"])
    if not sum(count["predicted"] for count in counts.values()):
        raise ValueError("No validation predictions found.")

    # Laplace smoothing avoids treating a single observation as certainty.
    return {
        label: {
            **count,
            "trust": (count["correct"] + 1) / (count["predicted"] + 2),
        }
        for label, count in counts.items()
    }


def main(baselines, output):
    profiles = {}
    for path in sorted(baselines.glob("*/six_class/predictions.csv")):
        with path.open(newline="", encoding="utf-8") as file:
            profiles[path.parent.parent.name] = trust_profile(csv.DictReader(file))
    if not profiles:
        raise ValueError("Run a six-class baseline before generating trust profiles.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    print(f"Saved class-specific trust for {len(profiles)} model(s) to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, default=Path("artifacts/baselines"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/trust/profiles.json"))
    args = parser.parse_args()
    main(args.baselines, args.output)
