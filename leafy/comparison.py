"""Replay frozen decisions and generate a GitHub-readable test report without network access."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from leafy import LABELS
from leafy.consensus import MODELS
from leafy.hosted import NAMES, PUBLISHED, REVIEW, rows
from leafy.reevaluate import assess, decide, report, risk_cutoff
from leafy.trust import trust_profile

ROOT = Path("results/artifacts")
OUT = Path("results/comparison")
CNN = dict(zip(MODELS, ("EfficientNet-B0", "ResNet-18")))
VARIANTS = ("Full controller", "No class trust", "No retrieval score",
            "Majority gate only", "First scores only", "Primary alone")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(source, expected):
    data = {r["path"]: r for r in source}
    if len(data) != len(source) or {p: (r["split"], r["true_label"]) for p, r in data.items()} != expected:
        raise ValueError("Duplicate paths or inconsistent split membership")
    return data


def replay(cases, predictions, primary, variant):
    models = tuple(predictions)
    profiles = {m: trust_profile(predictions[m].values()) for m in models}
    work = deepcopy(cases)
    if variant == "No class trust":
        for profile in profiles.values():
            for stats in profile.values():
                stats["trust"] = 1.0
    for c in work:
        c["trust"] = [profiles[m][c[m]]["trust"] for m in models]
        if variant == "First scores only" and c["revisit"]:
            for m in models:
                first = json.loads(predictions[m][c["path"]]["probabilities"])
                c[m + "_views"] = [first] * len(c[m + "_views"])
        if variant == "Primary alone":
            c["revisit"] = False
        assess(c, profiles, primary, models,
               retrieval_weight=0 if variant == "No retrieval score" else 0.2)
    threshold = risk_cutoff(work)
    decisions = []
    for c in work:
        d = decide(c, threshold, models, gate=variant != "Majority gate only")
        if variant == "Primary alone":
            d.update(action="retain", final=d["initial"])
        d["true_label"] = predictions[primary][c["path"]]["true_label"]
        decisions.append(d)
    return decisions, threshold


def evaluate_pair(name, folder, predictions, expected, tables):
    saved = indexed(rows(folder / "decisions.csv"), expected)
    cases = read(folder / "evidence.json")
    metrics = read(folder / "metrics.json")
    if len(cases) != 180 or {c["path"] for c in cases} != set(expected):
        raise ValueError("Incomplete evidence")
    for c in cases:
        for m, preds in predictions.items():
            r = preds[c["path"]]
            if c["split"] != r["split"] or c[m] != r["predicted_label"]:
                raise ValueError("Evidence and first predictions differ")
    for variant in VARIANTS:
        decisions, cutoff = replay(cases, predictions, metrics["primary"], variant)
        test = [r for r in decisions if r["split"] == "test"]
        stats = report(test, tuple(predictions))
        if variant == VARIANTS[0]:
            for d in decisions:
                if any(saved[d["path"]][key] != d[key] for key in ("initial", "action", "final", "status")):
                    raise ValueError("Full replay failed to reproduce the published decisions")
            for label, key in [("Majority conflict", "original_detector"), ("Risk gate", "new_detector"),
                               ("Matched flag count", "new_detector_at_original_flag_count")]:
                tables["detectors"].append({"pair": name, "rule": label, **stats[key]})
        accepted = [r for r in test if r["action"] != "defer"]
        common = [r for r in accepted if saved[r["path"]]["action"] != "defer"]
        def accuracy(key, reference=False):
            if common:
                return sum((saved[r["path"]] if reference else r)[key] == r["true_label"]
                           for r in common) / len(common)
        tables["ablations"].append({
            "pair": name, "variant": variant, "accepted": len(accepted),
            "coverage": stats["coverage"], "before": stats["initial_accuracy_on_accepted"],
            "after": stats["final_accuracy_on_accepted"], "macro_f1": stats["accepted_macro_f1"],
            "common_n": len(common), "common_variant": accuracy("final"),
            "common_full": accuracy("final", True), "revised": stats["revised"],
            "deferred": stats["deferred"], "fixed": stats["errors_fixed"],
            "lost": stats["correct_answers_lost"], "cutoff": cutoff if variant != "Primary alone" else None})


def compare(expected, pairs):
    tables = {k: [] for k in ("models", "class_f1", "expansion", "ablations", "detectors")}
    matrices = {}
    test = [p for p, (s, _) in expected.items() if s == "test"]
    y = [expected[p][1] for p in test]
    for pair, folder, names, files in pairs:
        predictions = {}
        for model, display in names.items():
            data = indexed(rows(files[model]), expected)
            predictions[model] = data
            pred = [data[p]["predicted_label"] for p in test]
            if not set(pred) <= set(LABELS):
                raise ValueError("Invalid prediction")
            scores = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
            matrices[display] = confusion_matrix(y, pred, labels=LABELS)
            avg = scores["macro avg"]
            tables["models"].append(dict(model=display, accuracy=scores["accuracy"],
                                          precision=avg["precision"], recall=avg["recall"], macro_f1=avg["f1-score"]))
            tables["class_f1"].append({"model": display, **{k: scores[k]["f1-score"] for k in LABELS}})
            if model in CNN:
                with (files[model].parents[1] / "four_class/predictions.csv").open(newline="") as file:
                    old = indexed(list(csv.DictReader(file)), {p: v for p, v in expected.items() if v[1] in LABELS[:4]})
                shared = [p for p in test if p in old]
                def acc(records):
                    return sum(records[p]["predicted_label"] == expected[p][1] for p in shared) / len(shared)
                tables["expansion"].append(dict(model=display, shared_n=len(shared), four_class=acc(old),
                                                 six_class=acc(data), change=acc(data)-acc(old)))
        evaluate_pair(pair, folder, predictions, expected, tables)
    return tables, matrices


def build():
    state = read(REVIEW)
    data = rows()
    if (not state["finished"] or not all(r[m] in LABELS for m in NAMES for r in data)
            or any(state["completed"][m] != state["selected"] for m in NAMES)):
        raise ValueError("Paired review is incomplete")
    expected = {r["path"]: (r["split"], r["true_label"]) for r in data}
    for model in NAMES:
        records = indexed(rows(PUBLISHED / (model.replace("/", "-") + ".csv")), expected)
        if any(records[r["path"]]["predicted_label"] != r[model] for r in data):
            raise ValueError("Published predictions differ from the first-pass checkpoint")
    if sum(c["revisit"] for c in read(PUBLISHED / "evidence.json")) != state["selected"]:
        raise ValueError("Review count mismatch")
    pairs = [("CNN", ROOT / "reevaluation", CNN,
              {m: ROOT / "baselines" / m / "six_class/predictions.csv" for m in CNN}),
             ("Cloud", PUBLISHED, NAMES, {m: PUBLISHED / (m.replace("/", "-") + ".csv") for m in NAMES})]
    tables, matrices = compare(expected, pairs)
    from leafy.figures import render
    render(tables, matrices, OUT)


if __name__ == "__main__":
    build()
