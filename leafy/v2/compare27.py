"""Compare selected checkpoints on identical validation rows, without test access."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from leafy import LABELS
from leafy.cornell import records
from leafy.v2.download27 import OUT
from leafy.v2.features23 import KEYS


def compare():
    rows = [r for r in records(Path("experiments/v24/replay.csv")) if r["split"] == "validation"]
    ids = [r["file"] for r in rows]
    truth = np.array([LABELS.index(r["label"]) for r in rows])
    result = {}
    for name in KEYS:
        result[name] = {}
        for version in ("24", "27"):
            with np.load(f"artifacts/v{version}/gpu/{name}.npz", allow_pickle=False) as data:
                if data["ids"][:len(rows)].tolist() != ids or not np.array_equal(
                        data["targets"][:len(rows)], truth):
                    raise ValueError("Validation order or labels changed")
                pred = data["logits"][:len(rows)].argmax(1)
            scores = {}
            for source in ("field", "v2"):
                mask = np.array([r["source"] == source for r in rows])
                scores[source] = dict(
                    n=int(mask.sum()),
                    macro_f1=float(f1_score(truth[mask], pred[mask],
                                            labels=np.unique(truth[mask]), average="macro")),
                    correct={LABELS[i]: int(((pred == i) & (truth == i) & mask).sum())
                             for i in np.unique(truth[mask])})
            result[name][version] = scores
    (OUT / "common_validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    compare()
