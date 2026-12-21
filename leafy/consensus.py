"""Flag shared predictions contradicted by a majority of CLIP neighbors."""

import csv
import json
from collections import Counter
from pathlib import Path

from leafy import LABELS

MODELS = ("efficientnet_b0", "resnet18")


def detect(first, second, neighbors):
    votes = Counter(hit["label"] for hit in neighbors)
    alternative, count = votes.most_common(1)[0]
    majority = alternative if count > len(neighbors) / 2 else None
    if first != second:
        status = "disagreement"
    elif majority and majority != first:
        status = "review"
    else:
        status = "unflagged_agreement"
    return status, majority, count


def read_predictions(model, expected, *, details=False):
    path = Path("artifacts/baselines") / model / "six_class/predictions.csv"
    predictions = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = row["path"]
            if key in predictions or expected.get(key) != (row["split"], row["true_label"]):
                raise ValueError(f"Duplicate or mismatched prediction in {path}: {key}")
            if row["predicted_label"] not in LABELS:
                raise ValueError(f"Unknown prediction for {key}")
            predictions[key] = row if details else row["predicted_label"]
    if predictions.keys() != expected.keys():
        raise ValueError(f"Incomplete predictions in {path}")
    return predictions


def summarize(rows, models=MODELS):
    agreements = [row for row in rows if row["status"] != "disagreement"]
    flagged = [row for row in agreements if row["status"] == "review"]
    errors = sum(row[models[0]] != row["true_label"] for row in agreements)
    caught = sum(row[models[0]] != row["true_label"] for row in flagged)
    return {
        "images": len(rows),
        "agreements": len(agreements),
        "disagreements": len(rows) - len(agreements),
        "shared_errors": errors,
        "flagged": len(flagged),
        "errors_caught": caught,
        "errors_missed": errors - caught,
        "correct_agreements_flagged": len(flagged) - caught,
        "flag_precision": caught / len(flagged) if flagged else None,
        "shared_error_recall": caught / errors if errors else None,
    }


def read_neighbors():
    source = Path("artifacts/retrieval/neighbors.json")
    queries = json.loads(source.read_text(encoding="utf-8"))
    expected = {row["path"]: (row["split"], row["true_label"]) for row in queries}
    if not queries or len(expected) != len(queries):
        raise ValueError("Expected unique held-out queries")
    return queries, expected


def load_queries(*, details=False):
    queries, expected = read_neighbors()
    predictions = {model: read_predictions(model, expected, details=details) for model in MODELS}
    return queries, predictions


def main():
    queries, predictions = load_queries()
    decisions = []
    for query in queries:
        labels = {model: predictions[model][query["path"]] for model in MODELS}
        status, majority, votes = detect(*labels.values(), query["neighbors"])
        decisions.append({
            "path": query["path"],
            "split": query["split"],
            **labels,
            "majority_label": majority,
            "top_vote_count": votes,
            "status": status,
            "true_label": query["true_label"],
        })
    metrics = {
        split: summarize([row for row in decisions if row["split"] == split])
        for split in ("validation", "test")
    }
    output = Path("artifacts/consensus")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "decisions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
