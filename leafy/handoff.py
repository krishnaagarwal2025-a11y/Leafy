"""Export or restore portable prediction records without copying API credentials."""

import argparse
import json
import re
import shutil
from pathlib import Path

from leafy.agents import OUTPUT, cloud_progress, parse_answer

SNAPSHOT = Path("results")
CACHE = OUTPUT / "cache"
ANSWERS = SNAPSHOT / "answers.json"
NEIGHBORS = Path("artifacts/retrieval/neighbors.json")


def validate(key, answer):
    if not re.fullmatch(r"[a-f0-9]{64}", key) or set(answer) != {"scores", "rationale"}:
        raise ValueError("Unexpected cache record")
    parse_answer(answer)


def restore():
    records = json.loads(ANSWERS.read_text(encoding="utf-8"))
    CACHE.mkdir(parents=True, exist_ok=True)
    count = 0
    for key, answer in records.items():
        validate(key, answer)
        target = CACHE / (key + ".json")
        if not target.exists():
            with target.open("x", encoding="utf-8") as file:
                json.dump(answer, file)
            count += 1
    if not NEIGHBORS.exists():
        NEIGHBORS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SNAPSHOT / NEIGHBORS, NEIGHBORS)
    print(f"Restored {count} answers. Existing files preserved.")


def export():
    records = {}
    for path in sorted(CACHE.glob("*.json")):
        answer = json.loads(path.read_text(encoding="utf-8"))
        validate(path.stem, answer)
        records[path.stem] = answer
    if ANSWERS.exists() and not json.loads(ANSWERS.read_text(encoding="utf-8")).keys() <= records.keys():
        raise ValueError("Restore the previous snapshot before exporting")
    cloud_progress(records)
    SNAPSHOT.mkdir(exist_ok=True)
    ANSWERS.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(OUTPUT / "cloud/progress.csv", SNAPSHOT / "progress.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["restore", "export"])
    args = parser.parse_args()
    (restore if args.action == "restore" else export)()
