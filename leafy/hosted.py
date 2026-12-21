"""Bounded first-pass and selective review jobs. All checkpoint times are UTC."""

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
REVIEW = Path("results/rechecks.json")
BLIND = Path("results/no_prompt.json")
FULL = Path("artifacts/agents/cloud/full")
PUBLISHED = Path("results") / FULL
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


def plan(data, deadlines, at):
    if not all(r[m] for r in data for m in NAMES):
        return "initial", due(data, deadlines, at)
    state = json.loads(REVIEW.read_text()) if REVIEW.exists() else None
    if state and state["finished"] and (PUBLISHED / "metrics.json").exists():
        return "done", []
    missing = [m for m in NAMES if not state or state["completed"][m] < state["selected"]]
    return "review", [m for m in missing if not deadlines.get(m)
                      or datetime.fromisoformat(deadlines[m]) <= at]


def research_plan(data, deadlines, at):
    stage, models = plan(data, deadlines, at)
    if stage != "done":
        return stage, models
    state = json.loads(BLIND.read_text()) if BLIND.exists() else None
    if state and state["finished"]:
        return "done", []
    return "blind", [m for m in NAMES
                     if (not state or state["completed"][m] < state["selected"])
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


def attempt(model, cases=None, blind=False):
    from leafy import agents

    try:
        if not os.getenv(agents.API_KEYS[model], "").strip():
            raise ValueError("Missing key")
        if cases is None:
            agents.run((model,), True, max_new=12)
        else:
            agents.recheck(cases, (model,), max_new=12, blind=blind)
        return None, False
    except Exception as exc:
        # Never send raw provider responses or credentials to Actions logs.
        limited = isinstance(exc, RuntimeError) and str(exc).startswith(model + " quota reached.")
        hint = re.search(r"Retry after ([0-9.]+)s", str(exc)) if limited else None
        delay = float(hint[1]) + 2 if hint else 3600
        until = (now() + timedelta(seconds=delay)).isoformat(timespec="seconds")
        print(model, "quota" if limited else type(exc).__name__, "retry from", until)
        return until, not limited


def collect_views(cases, models, outcomes, *, blind=False):
    from leafy import agents

    agents.recheck(cases, agents.CLOUD_AGENTS, max_new=0, blind=blind)
    pending = [m for m in models if any(m + "_views" not in c for c in cases)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {m: pool.submit(attempt, m, cases, blind) for m in pending}
        outcomes.update({m: task.result() for m, task in tasks.items()})
    return {m: sum(m + "_views" in c for c in cases) for m in NAMES}


def blind_batch(models, outcomes):
    # Keep the same selected images and prior answers. Exclude all retrieval data
    # and guided replies from the records passed to the prompt builder.
    evidence = json.loads((PUBLISHED / "evidence.json").read_text())
    cases = [{k: c[k] for k in ("path", *NAMES)} for c in evidence if c["revisit"]]
    if len(cases) != json.loads(REVIEW.read_text())["selected"]:
        raise ValueError("Review set changed")
    completed = collect_views(cases, models, outcomes, blind=True)
    scores = {c["path"]: {m: c[m + "_views"][0] for m in NAMES if m + "_views" in c}
              for c in cases}
    if BLIND.exists():
        for path, prior in json.loads(BLIND.read_text())["scores"].items():
            if any(scores[path].get(m) != value for m, value in prior.items()):
                raise ValueError("Previous no-prompt answer changed")
    return dict(selected=len(cases), completed=completed, scores=scores,
                finished=all(n == len(cases) for n in completed.values()))


def paired_batch(models, outcomes):
    from leafy import agents

    state = {"selected": 0, "completed": dict.fromkeys(NAMES, 0)}

    def review(cases):
        state["selected"] = len(cases)
        # Load even the answers belonging to an agent still waiting on quota.
        state["completed"] = collect_views(cases, models, outcomes)
        return all(n == len(cases) for n in state["completed"].values())

    metrics = agents.run(agents.CLOUD_AGENTS, True, max_new=0, paired_review=review)
    state["finished"] = metrics is not None
    return state, metrics


def first_pass_metrics(model, expected):
    from sklearn.metrics import classification_report, confusion_matrix

    predictions = rows(FULL / (model.replace("/", "-") + ".csv"))
    if {r["path"]: (r["split"], r["true_label"]) for r in predictions} != expected:
        raise ValueError("Prediction split mismatch")
    scores = {}
    for split in ("validation", "test"):
        part = [r for r in predictions if r["split"] == split]
        truth = [r["true_label"] for r in part]
        labels = [r["predicted_label"] for r in part]
        bins = [0.0] * 10
        for row in part:
            confidence = float(row["confidence"])
            correct = row["true_label"] == row["predicted_label"]
            bins[min(int(confidence * 10), 9)] += confidence - correct
        scores[split] = {
            "report": classification_report(truth, labels, labels=LABELS, output_dict=True, zero_division=0),
            "labels": list(LABELS),
            "confusion_matrix": confusion_matrix(truth, labels, labels=LABELS).tolist(),
            "top_label_ece_10_equal_width_bins": sum(map(abs, bins)) / len(part),
        }
    return scores


def publish_final(data, state, metrics):
    expected = {r["path"]: (r["split"], r["true_label"]) for r in data}
    decisions = rows(FULL / "decisions.csv")
    if {r["path"]: (r["split"], r["true_label"]) for r in decisions} != expected:
        raise ValueError("Final decisions do not match the original split")
    if any(n != state["selected"] for n in state["completed"].values()):
        raise ValueError("Incomplete paired review")
    for split in ("validation", "test"):
        part = metrics[split]
        actions = Counter(r["action"] for r in decisions if r["split"] == split)
        if (part["new_detector"]["images"] != 90 or
                [actions[k] for k in ("retain", "revise", "defer")] !=
                [part[k] for k in ("retained", "revised", "deferred")]):
            raise ValueError("Decision totals differ from reported metrics")
    if sum(metrics[s]["rechecked"] for s in ("validation", "test")) != state["selected"]:
        raise ValueError("Recheck count mismatch")
    metrics["first_pass"] = {m: first_pass_metrics(m, expected) for m in NAMES}
    (FULL / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    for name in ("decisions.csv", "evidence.json", "trust.json", "metrics.json"):
        shutil.copyfile(FULL / name, PUBLISHED / name)


def document(data, deadlines, total, state=None, metrics=None, blind=None):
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
    if state:
        lines += ["", f"**Selective review** covers {state['selected']} images.", ""]
        for m, n in state["completed"].items():
            retry = deadlines.get(m) or "next scheduled run"
            suffix = "" if n == state["selected"] else f" (resume from {retry})"
            lines.append(f"- {NAMES[m]} completed {n}/{state['selected']}{suffix}")
        if metrics:
            lines += ["", f"[Final results]({PUBLISHED.as_posix()}/metrics.json) include 90 validation "
                      "and 90 test decisions. Accuracy below uses the same accepted images before "
                      "and after review.", "",
                      "| Split | Retained | Revised | Deferred | Coverage | Before | After | Macro-F1 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for split in ("validation", "test"):
                r = metrics[split]
                values = [r[k] for k in ("coverage", "initial_accuracy_on_accepted",
                                         "final_accuracy_on_accepted", "accepted_macro_f1")]
                scores = " | ".join("N/A" if v is None else f"{v:.2%}" for v in values)
                lines.append(f"| {split} | {r['retained']} | {r['revised']} | {r['deferred']} | {scores} |")
    elif paired == 180:
        lines += ["", "Both first passes are complete. Selective review starts on the next run."]
    else:
        lines += ["", "Partial coverage. Paired review starts automatically after both first passes."]
    if blind:
        lines += ["", "**Second opinions without retrieval in the prompt**", ""]
        for m, n in blind["completed"].items():
            retry = "finished" if n == blind["selected"] else deadlines.get(m) or "next run"
            lines.append(f"- {NAMES[m]} {n}/{blind['selected']} ({retry})")
        if blind["finished"]:
            lines += ["", "[Research comparisons](results/research/README.md)"]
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
    stage, models = research_plan(old, deadlines, now())
    if not models:
        return
    handoff.restore()
    agents.cloud_progress()
    if rows(agents.OUTPUT / "cloud/progress.csv") != old:
        raise RuntimeError("Cache mismatch. Stopping before live requests.")
    state = metrics = None
    outcomes = {}
    blind = None
    if stage == "blind":
        blind = blind_batch(models, outcomes)
    elif stage == "review":
        state, metrics = paired_batch(models, outcomes)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = dict(zip(models, pool.map(attempt, models)))
    original = json.loads(handoff.ANSWERS.read_text())
    handoff.export()
    saved = json.loads(handoff.ANSWERS.read_text())
    if any(saved.get(k) != v for k, v in original.items()):
        raise RuntimeError("Previous answers changed")
    timings = json.loads(agents.TIMINGS.read_text()) if agents.TIMINGS.exists() else {}
    timings.update({k: v for k, v in agents.NEW_TIMINGS.items() if k in saved})
    agents.TIMINGS.write_text(json.dumps(timings, indent=2, sort_keys=True) + "\n")
    data = rows()
    for model, (deadline, failed) in outcomes.items():
        deadlines[model] = deadline
    for model in (() if blind else NAMES if state else outcomes):
        if all(r[model] for r in data):
            name = model.replace("/", "-") + ".csv"
            src = agents.OUTPUT / "cloud/full" / name
            dest = Path("results") / src
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    RETRY.write_text(json.dumps(deadlines, indent=2) + "\n")
    if metrics:
        publish_final(data, state, metrics)
    if state:
        REVIEW.write_text(json.dumps(state, indent=2) + "\n")
    if blind:
        BLIND.write_text(json.dumps(blind, indent=2) + "\n")
        document(data, deadlines, len(saved), json.loads(REVIEW.read_text()),
                 json.loads((PUBLISHED / "metrics.json").read_text()), blind)
    else:
        document(data, deadlines, len(saved), state, metrics)
    with open(os.environ["GITHUB_OUTPUT"], "a") as file:
        print(f"reviewed={str(metrics is not None).lower()}", file=file)
        print(f"finished={str(bool(blind and blind['finished'])).lower()}", file=file)
        print(f"failed={str(any(err for _, err in outcomes.values())).lower()}", file=file)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        stage, ready = research_plan(rows(), json.loads(RETRY.read_text()), now())
        print("ready=" + str(bool(ready)).lower())
        print("reviewed=" + str(stage == "done").lower())
        print("missing_report=" + str(stage == "blind" and not Path("results/comparison/README.md").exists()).lower())
    elif sys.argv[1] == "fetch":
        fetch_images()
    elif sys.argv[1] == "run":
        run_batch()
