"""Bounded first-pass jobs for GitHub Actions. All checkpoint times are UTC."""

import csv
import json
import os
import re
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from leafy import LABELS

PROGRESS = Path("results/progress.csv")
RETRY = Path("results/retry.json")
NAMES = {"gemini-helium": "Gemini Helium", "qwen/qwen3.8-27b": "Qwen 3.8 27B"}


def now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def rows(path=PROGRESS):
    with path.open(encoding="utf-8", newline="") as file:
        data = list(csv.DictReader(file))
    counts = Counter((r["split"], r["true_label"]) for r in data)
    if len({r["path"] for r in data}) != 180 or len(data) != 180 or any(
        counts[s, label] != 15 for s in ("validation", "test") for label in LABELS
    ):
        raise ValueError("Expected the original balanced 90/90 split")
    return data


def due(data, deadlines, at):
    return [m for m in NAMES if any(not r[m] for r in data)
            and (not deadlines.get(m) or datetime.fromisoformat(deadlines[m]) <= at)]


def fetch_images():
    from leafy.agents import ROOT
    from leafy.download import REPOSITORY, REVISION, blob_hash, fetch

    with open("results/data/raw/appleleaf9/source_manifest.csv", encoding="utf-8") as file:
        manifest = {r["path"]: r for r in csv.DictReader(file)}

    def download(row):
        item = manifest[row["path"]]
        target = ROOT / row["path"]
        if item["source_revision"] != REVISION or not target.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Unexpected source or path")
        if target.exists() and blob_hash(target.read_bytes()) == item["blob_sha"]:
            return
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/"
        content = fetch(url + quote(item["source_path"], safe="/"))
        if blob_hash(content) != item["blob_sha"]:
            raise ValueError("Image failed verification")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, rows()))


def attempt(model):
    from leafy import agents

    try:
        if not os.getenv(agents.API_KEYS[model], "").strip():
            raise ValueError("Missing key")
        agents.run((model,), True, max_new=12)
        return None, False
    except Exception as exc:
        # Never send raw provider responses or credentials to Actions logs.
        limited = isinstance(exc, RuntimeError) and str(exc).startswith(model + " quota reached.")
        hint = re.search(r"Retry after ([0-9.]+)s", str(exc)) if limited else None
        delay = float(hint[1]) + 2 if hint else 3600
        until = (now() + timedelta(seconds=delay)).isoformat(timespec="seconds")
        print(model, "quota" if limited else type(exc).__name__, "retry from", until)
        return until, not limited


def document(data, deadlines, total):
    paired = sum(all(r[m] for m in NAMES) for r in data)
    lines = [f"Updated {now().isoformat()} by GitHub Actions. **{paired}/180 paired**. "
             f"The {total} cache records include the local Ollama preview.", "",
             "| First pass | Healthy | Black rot | Rust | Scab | Powdery mildew | Alternaria leaf spot | Complete | Remaining | Earliest retry (UTC) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for m, label in NAMES.items():
        c = Counter(r["true_label"] for r in data if r[m])
        n = sum(c.values())
        retry = "Finished" if n == 180 else deadlines.get(m) or "Next scheduled run"
        lines.append("| " + " | ".join([label, *[str(c[k]) for k in LABELS],
                                         f"{n}/180", str(180-n), retry]) + " |")
    lines += ["", "Both first passes are complete. Continue with paired re-evaluation."
              if paired == 180 else "Partial coverage. Wait for both first passes before paired evaluation."]
    path = Path("HANDOFF.md")
    before, rest = path.read_text(encoding="utf-8").split("<!-- progress:start -->")
    _, after = rest.split("<!-- progress:end -->")
    path.write_text(before + "<!-- progress:start -->\n" + "\n".join(lines)
                    + "\n<!-- progress:end -->" + after, encoding="utf-8")
    return paired


def run_batch():
    from leafy import agents, handoff

    old = rows()
    deadlines = json.loads(RETRY.read_text())
    models = due(old, deadlines, now())
    if not models:
        return
    handoff.restore()
    agents.cloud_progress()
    if rows(agents.OUTPUT / "cloud/progress.csv") != old:
        raise RuntimeError("Cache mismatch. Stopping before live requests.")
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = dict(zip(models, pool.map(attempt, models)))
    original = json.loads(handoff.ANSWERS.read_text())
    handoff.export()
    saved = json.loads(handoff.ANSWERS.read_text())
    if any(saved.get(k) != v for k, v in original.items()):
        raise RuntimeError("Previous answers changed")
    data = rows()
    for model, (deadline, failed) in outcomes.items():
        deadlines[model] = deadline
        if all(r[model] for r in data):
            name = model.replace("/", "-") + ".csv"
            src = agents.OUTPUT / "cloud/full" / name
            dest = Path("results") / src
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    RETRY.write_text(json.dumps(deadlines, indent=2) + "\n")
    paired = document(data, deadlines, len(saved))
    with open(os.environ["GITHUB_OUTPUT"], "a") as file:
        print(f"finished={str(paired == 180).lower()}", file=file)
        print(f"failed={str(any(err for _, err in outcomes.values())).lower()}", file=file)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        ready = due(rows(), json.loads(RETRY.read_text()), now())
        print("ready=" + str(bool(ready)).lower())
    elif sys.argv[1] == "fetch":
        fetch_images()
    elif sys.argv[1] == "run":
        run_batch()
