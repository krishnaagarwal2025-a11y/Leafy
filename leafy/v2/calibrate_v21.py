"""Validation-only policy selection and deterministic five-fold diagnostic."""
import json
from collections import Counter

from leafy import LABELS
from leafy.v2.controller_v21 import PROFILE, assess, decide
from leafy.v2.replay_v21 import MANIFEST, cache_dir, sha256_file, validation


def load_cases():
    folder = cache_dir()
    cases = []
    for row in validation():
        result = json.loads((folder / (row["blob_sha"] + ".json")).read_text(encoding="utf8"))
        case = assess(result)
        case.update(truth=row["label"], baseline=result["decision"]["final"],
                    fold=int(row["blob_sha"], 16) % 5)
        cases.append(case)
    return cases


def metrics(rows, answers):
    counts = Counter()
    for c, final in zip(rows, answers, strict=True):
        correct = c["truth"] == c["primary"]
        counts["accepted"] += bool(final)
        counts["errors"] += bool(final) and final != c["truth"]
        counts["correct_deferred"] += correct and not final
        counts["harmful_revisions"] += correct and bool(final) and final != c["primary"]
        counts["fixes"] += not correct and final == c["truth"]
        counts["new_errors"] += bool(final) and final != c["truth"] and c["baseline"] != final
    n = len(rows)
    a = counts["accepted"]
    return dict(counts, total=n, deferred=n-a, coverage=a/n if n else None,
                accepted_accuracy=1-counts["errors"]/a if a else None)


def fit(rows):
    # Require repeated correct switches before enabling revisions, with no wrong switches.
    candidates = [c for c in rows if c["gate"] == "supported_revision"]
    allow = len(candidates) >= 5 and all(c["alternative"] == c["truth"] for c in candidates)
    # Largest coverage with no new errors, preferring the smallest cutoff on ties.
    options = []
    for step in range(21):
        profile = dict(cutoff=step / 100, allow_revision=allow)
        scores = metrics(rows, [decide(c, profile)[1] for c in rows])
        if not scores["new_errors"] and not scores["harmful_revisions"]:
            options.append((scores["accepted"], profile))
    return max(options, key=lambda pair: pair[0])[1]


def evaluate(rows):
    profile = fit(rows)
    folds = [fit([c for c in rows if c["fold"] != i]) for i in range(5)]
    def compare(group):
        return dict(v2=metrics(group, [c["baseline"] for c in group]),
                    v21_fit=metrics(group, [decide(c, profile)[1] for c in group]),
                    v21_out_of_fold=metrics(group, [decide(c, folds[c["fold"]])[1] for c in group]))
    return profile, dict(validation_manifest_sha256=sha256_file(MANIFEST), folds=folds,
                         gates=dict(Counter(c["gate"] for c in rows)), overall=compare(rows),
                         by_class={l: compare([c for c in rows if c["truth"] == l]) for l in LABELS})


if __name__ == "__main__":
    profile, report = evaluate(load_cases())
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    for dest, obj in ((PROFILE, profile), (PROFILE.with_name("validation.json"), report)):
        dest.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(profile, report["overall"])
