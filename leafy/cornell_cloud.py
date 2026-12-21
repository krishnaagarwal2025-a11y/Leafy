"""Separate, resumable Cornell evaluation for the two cloud agents."""

import csv
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from leafy.hosted import NAMES, PUBLISHED, now

OUT = Path("results/cornell/cloud")
STATE = OUT / "checkpoint.json"
FIELD = OUT.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample():
    with (FIELD / "audit.csv").open(newline="", encoding="utf-8") as f:
        eligible = [r for r in csv.DictReader(f) if r["status"] == "eligible"]
    groups = []
    for label in ("healthy", "rust", "scab"):
        group = sorted((r for r in eligible if r["label"] == label),
                       key=lambda r: hashlib.sha256(("42:" + r["sha256"]).encode()).digest())
        if len(group) < 15:
            raise ValueError("Not enough screened field images")
        groups.append(group[:15])
    return {r["image_id"]+".jpg": r for trio in zip(*groups) for r in trio}


def load():
    if STATE.exists():
        return read(STATE)
    return dict(finished=False, phase="initial", retry={}, paths=[],
                initial={m: {} for m in NAMES}, review={m: {} for m in NAMES})


def ready(state):
    if state["finished"] or not all(p.exists() for p in (
            FIELD / "metrics.json", Path("results/research/latency.csv"),
            PUBLISHED / "metrics.json", PUBLISHED / "trust.json")):
        return []
    phase = state["phase"]
    total = 45 if phase == "initial" else len(state["selected"])
    return [m for m in NAMES if len(state[phase][m]) < total and
            (not state["retry"].get(m) or datetime.fromisoformat(state["retry"][m]) <= now())]


def fetch():
    from leafy.cornell import DATA, images
    pending = sample()
    for i, (label, content) in enumerate(images()):
        path = f"cornell_{i:04d}.jpg"
        if path in pending:
            r = pending.pop(path)
            if label != r["label"] or hashlib.sha256(content).hexdigest() != r["sha256"]:
                raise ValueError("Field sample changed")
            (DATA / path).write_bytes(content)
        if not pending:
            return
    raise ValueError("Field images missing")


def process(state, queries, models, predict, profiles, frozen):
    from leafy.agents import review_prompt, API_KEYS
    from leafy.reevaluate import assess, decide, evidence
    phase = state["phase"]
    if state["paths"] and list(queries) != state["paths"]:
        raise ValueError("The frozen field cohort changed")
    state["paths"] = list(queries)

    def cases():
        return {p: evidence(q, state["initial"], profiles, tuple(NAMES)) for p, q in queries.items()}

    selected = {}
    if phase == "review":
        selected = {p: c for p, c in cases().items() if c["revisit"]}
        if list(selected) != state["selected"]:
            raise ValueError("The review subset changed")

    def attempt(m):
        saved = state[phase][m]
        pending = [p for p in (queries if phase == "initial" else selected) if p not in saved]
        try:
            if not os.getenv(API_KEYS[m], "").strip():
                raise ValueError("Missing key")
            for p in pending[:12]:
                prompt = "" if phase == "initial" else review_prompt(selected[p], m)
                saved[p] = predict(m, p, prompt)
            return None, False
        except Exception as exc:
            limited = str(exc).startswith(m + " quota reached.")
            hint = re.search(r"Retry after ([0-9.]+)s", str(exc)) if limited else None
            seconds = float(hint[1]) + 2 if hint else 3600
            print(m, "quota" if limited else type(exc).__name__)
            return (now()+timedelta(seconds=seconds)).isoformat(), not limited

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = dict(zip(models, pool.map(attempt, models)))
    for m, (deadline, _) in outcomes.items():
        state["retry"][m] = deadline
    failed = any(error for _, error in outcomes.values())
    if any(set(state["initial"][m]) != set(queries) for m in NAMES):
        return None, failed
    all_cases = cases()
    state["phase"] = "review"
    state["selected"] = [p for p, c in all_cases.items() if c["revisit"]]
    if any(set(state["review"][m]) != set(state["selected"]) for m in NAMES):
        return None, failed
    decisions = []
    for p, case in all_cases.items():
        if case["revisit"]:
            for m in NAMES:
                case[m + "_views"] = [state["review"][m][p]["probabilities"]]
        assess(case, profiles, frozen["primary"], tuple(NAMES))
        d = decide(case, frozen["risk_threshold"], tuple(NAMES))
        d["true_label"] = queries[p]["true_label"]
        decisions.append(d)
    state["finished"] = True
    return decisions, failed


def run():
    from leafy import agents, cornell
    from leafy.reevaluate import report
    state = load()
    cohort = sample()
    source = {q["path"]: q for q in read(FIELD / "neighbors.json")}
    queries = {p: source[p] for p in cohort}
    for p, r in cohort.items():
        if queries[p]["true_label"] != r["label"] or hashlib.sha256((cornell.DATA/p).read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("Cohort verification failed")

    def predict(m, p, prompt):
        return agents.predict(m, p, prompt, root=cornell.DATA, output=Path("artifacts/cornell"))

    decisions, failed = process(state, queries, ready(state), predict,
                                read(PUBLISHED / "trust.json"), read(PUBLISHED / "metrics.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Cornell cloud validation", "", "The seed-42 sample contains 15 screened images per shared class. "
             "Each agent uses its original six labels and AppleLeaf9 validation calibration.", ""]
    for m in NAMES:
        lines.append(f"- {m} completed {len(state['initial'][m])}/45 first looks and "
                     f"{len(state['review'][m])}/{len(state.get('selected', [])) if 'selected' in state else '?'} rechecks.")
    if decisions is not None:
        cnn = [r for r in cornell.records(FIELD/"decisions.csv") if r["path"] in cohort]
        if len(cnn) != 45 or len(decisions) != 45:
            raise ValueError("Unmatched cohort")
        comparison = {m: cornell.scores(cnn, m) for m in (*cornell.MODELS, "retrieval")}
        comparison["CNN controller"] = cornell.scores(cnn, "final")
        comparison.update({m: cornell.scores(decisions, m) for m in NAMES})
        comparison["Cloud controller"] = cornell.scores(decisions, "final")
        internal = {}
        for folder, models, name in [(cornell.BASE / "reevaluation", cornell.MODELS, "CNN"),
                                     (PUBLISHED, NAMES, "Cloud")]:
            test = [r for r in cornell.records(folder / "decisions.csv")
                    if r["split"] == "test" and r["true_label"] in cornell.SHARED]
            if len(test) != 45 or any(sum(r["true_label"] == k for r in test) != 15 for k in cornell.SHARED):
                raise ValueError("Unbalanced reference cohort")
            internal.update({m: cornell.scores(test, m) for m in models})
            internal[name + " controller"] = cornell.scores(test, "final")
        metrics = dict(matched_field=comparison, matched_internal=internal,
                       review=report(decisions, tuple(NAMES)))
        (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n")
        cornell.write(OUT/"decisions.csv", decisions)
        lines += ["", "Both sets have 15 images per shared diagnosis. Accuracy and macro-F1 use only "
                  "accepted decisions. Review counts can differ. Duplicate screening does not establish "
                  "independence of the photographed leaves or orchards.", "",
                  "| Set | Model | Accepted | Accuracy | Macro-F1 |", "| --- | --- | ---: | ---: | ---: |"]
        for group, table in (("AppleLeaf9", internal), ("Cornell", comparison)):
            for m, s in table.items():
                values = ["N/A" if s[k] is None else f"{s[k]:.2%}" for k in ("accuracy", "macro_f1")]
                lines.append(f"| {group} | {m} | {s['accepted']}/45 | {values[0]} | {values[1]} |")
    STATE.write_text(json.dumps(state, indent=2, allow_nan=False)+"\n")
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        print(f"finished={str(state['finished']).lower()}", file=f)
        print(f"failed={str(failed).lower()}", file=f)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        state = load()
        print("ready=" + str(bool(ready(state))).lower())
        print("done=" + str(state["finished"]).lower())
    elif sys.argv[1] == "fetch":
        fetch()
    elif sys.argv[1] == "run":
        run()
