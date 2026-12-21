"""Research comparisons using frozen predictions and a separate no-retrieval prompt arm."""

import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from leafy import LABELS
from leafy.comparison import CNN, ROOT, indexed, read
from leafy.hosted import BLIND, NAMES, PUBLISHED, REVIEW, rows

OUT = Path("results/research")
TIMES = Path("results/request_times.json")


def retrieval(expected):
    train = {r["path"]: r["label"] for r in read(ROOT / "retrieval/training.json")}
    if len(train) != 418 or train.keys() & expected.keys():
        raise ValueError("Retrieval index must contain only training images")
    queries = indexed(read(ROOT / "retrieval/neighbors.json"), expected)
    result = {}
    for path, q in queries.items():
        hits = q["neighbors"]
        if len(hits) != 5 or len({h["path"] for h in hits}) != 5:
            raise ValueError("Expected five distinct neighbors")
        scores = dict.fromkeys(LABELS, 0.0)
        for h in hits:
            weight = h["similarity"]
            if train.get(h["path"]) != h["label"] or not 0 <= weight <= 1.00001:
                raise ValueError("Invalid retrieval evidence")
            scores[h["label"]] += weight
        winner = max(scores, key=scores.get)
        result[path] = (winner, 1 - scores[winner] / sum(scores.values()), False)
    return result


def pool(case, models, weights):
    # Trust-weighted mean over agents, each contributing its mean view scores.
    scores = {k: sum(weights[m] * np.mean([v[k] for v in case[m + "_views"]])
                     for m in models) / sum(weights.values()) for k in LABELS}
    label = max(scores, key=scores.get)
    return label, 1 - scores[label], False


def validate_blind(cases, state):
    selected = {c["path"] for c in cases if c["revisit"]}
    if not state["finished"] or set(state["scores"]) != selected or state["selected"] != len(selected):
        raise ValueError("No-prompt experiment incomplete")
    for answers in state["scores"].values():
        if set(answers) != set(NAMES):
            raise ValueError("Unpaired answers")
        for scores in answers.values():
            if (set(scores) != set(LABELS) or not np.isclose(sum(scores.values()), 1)
                    or any(not 0 <= n <= 1 for n in scores.values())):
                raise ValueError("Invalid second opinion")


def strategies(expected, cloud=False):
    models = tuple(NAMES if cloud else CNN)
    folder = PUBLISHED if cloud else ROOT / "reevaluation"
    def source(m):
        return folder / (m.replace("/", "-") + ".csv") if cloud else ROOT / "baselines" / m / "six_class/predictions.csv"
    predictions = {m: indexed(rows(source(m)), expected) for m in models}
    cases = read(folder / "evidence.json")
    if len(cases) != 180 or {c["path"] for c in cases} != set(expected):
        raise ValueError("Missing evidence")
    decisions = indexed(rows(folder / "decisions.csv"), expected)
    val = [p for p, (s, _) in expected.items() if s == "validation"]
    correct = {m: sum(predictions[m][p]["predicted_label"] == expected[p][1] for p in val) for m in models}
    primary = max(models, key=correct.get)
    if primary != read(folder / "metrics.json")["primary"]:
        raise ValueError("Primary selection mismatch")
    weights = {m: (correct[m] + 1) / (len(val) + 2) for m in models}
    single = {p: (r["predicted_label"], 1 - float(r["confidence"]), False)
              for p, r in predictions[primary].items()}
    full = {p: (d["final"] or d["initial"], float(d["risk"]), d["action"] == "defer")
            for p, d in decisions.items()}
    methods = {"Retrieval only": retrieval(expected), "Best single": single,
               "Paper-inspired": {}, "Leafy": full}
    blind_cases = deepcopy(cases)
    if cloud:
        blind = read(BLIND)
        validate_blind(cases, blind)
        methods["No retrieval"] = {}
    for c in blind_cases:
        p = c["path"]
        if any(c[m] != predictions[m][p]["predicted_label"] for m in models):
            raise ValueError("Evidence mismatch")
        trigger = c[models[0]] != c[models[1]] or min(c["confidence"]) < 0.8
        if trigger and not c["revisit"]:
            raise ValueError("Missing required second look")
        methods["Paper-inspired"][p] = pool(c, models, weights) if trigger else single[p]
        if cloud:
            if c["revisit"]:
                for m in models:
                    c[m + "_views"] = [blind["scores"][p][m]]
            methods["No retrieval"][p] = pool(c, models, weights) if trigger else single[p]
    if cloud:
        # Isolate only the prompt change while holding the guided controller cutoff fixed.
        from leafy.reevaluate import assess, decide

        profiles = read(folder / "trust.json")
        threshold = read(folder / "metrics.json")["risk_threshold"]
        arm = {}
        for case in blind_cases:
            assess(case, profiles, primary, models)
            d = decide(case, threshold, models)
            arm[d["path"]] = (d["final"] or d["initial"], d["risk"], d["action"] == "defer")
        methods["No prompt evidence"] = arm
    return methods, primary


def curves(pair, methods, expected):
    test = [p for p, (s, _) in expected.items() if s == "test"]
    if len(test) != 90:
        raise ValueError("Expected 90 test images")
    budget = sum(methods["Leafy"][p][2] for p in test)
    curve, matched, details = [], [], []
    for name, values in methods.items():
        # Keep natural deferrals last. Break ties by blob id, never the class directory.
        order = sorted(test, key=lambda p: (values[p][2], values[p][1], Path(p).stem))
        y = [expected[p][1] for p in order]
        pred = [values[p][0] for p in order]
        errors = np.cumsum(np.array(y) != np.array(pred))
        for i, p in enumerate(order):
            details.append(dict(pair=pair, method=name, path=p, truth=y[i], prediction=pred[i],
                                risk=values[p][1], deferred=values[p][2], rank=i+1, accepted=i < 90-budget))
        for n, err in enumerate(errors, 1):
            curve.append(dict(pair=pair, method=name, accepted=n, reviewed=90-n, coverage=n/90,
                              errors=int(err), risk=err/n))
        for b in sorted({0, 9, 18, 27, budget}):
            n = 90-b
            matched.append(dict(pair=pair, method=name, reviewed=b, accepted=n, coverage=n/90,
                                errors=int(errors[n-1]) if n else 0,
                                accuracy=1-errors[n-1]/n if n else None,
                                macro_f1=f1_score(y[:n], pred[:n], labels=LABELS, average="macro",
                                                  zero_division=0) if n else None,
                                leafy_budget=b == budget, aurc=float(np.mean(errors / np.arange(1,91)))))
    return curve, matched, details


def timings():
    data = read(TIMES) if TIMES.exists() else {}
    result = []
    for m, name in NAMES.items():
        for phase in ("initial", "review", "blind"):
            values = [v["seconds"] for v in data.values() if v["model"] == m and v["phase"] == phase]
            result.append(dict(model=name, phase=phase, measured=len(values),
                               mean_s=np.mean(values) if values else None,
                               median_s=np.median(values) if values else None,
                               p95_s=np.percentile(values, 95) if values else None))
    return result


def write(out, filename, data):
    with (out / filename).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def draw(out, records, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, len(pairs), figsize=(6.7 * len(pairs), 4.7), squeeze=False, layout="constrained")
    colors = ["#b05b19", "#64748b", "#3767bd", "#007566", "#993c79", "#7746b4"]
    for ax, pair in zip(axes[0], pairs):
        for i, method in enumerate(pairs[pair]):
            points = [r for r in records if r["pair"] == pair and r["method"] == method and r["coverage"] >= .5]
            ax.plot([r["coverage"] for r in points], [r["risk"] for r in points],
                    color=colors[i], lw=2.7 if method == "Leafy" else 1.6, label=method,
                    linestyle="--" if i > 3 else "-")
        ax.set_title(pair + " pair   /   90 test images", loc="left", weight="bold")
        ax.set(xlabel="Share accepted", ylabel="Error rate among accepted images", ylim=(0, None))
        ax.grid(alpha=.18)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False)
    fig.savefig(out / "risk_coverage.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def build(cloud=True, out=OUT):
    data = rows()
    if cloud and (not read(REVIEW)["finished"] or not all(r[m] in LABELS for r in data for m in NAMES)):
        raise ValueError("Wait for paired review")
    expected = {r["path"]: (r["split"], r["true_label"]) for r in data}
    pairs, curves_all, summary, details = {}, [], [], []
    lines = ["# Matched human-review budgets", "",
             "Each method ranks the same 90 test images. The table uses Leafy's actual number of "
             "deferrals for each pair. Methods may defer different images. Lower risk and lower area "
             "under the risk–coverage curve (AURC) are better.", ""]
    def pct(n):
        return "N/A" if n is None else f"{n:.2%}"
    for pair in (["CNN", "Cloud"] if cloud else ["CNN"]):
        methods, primary = strategies(expected, pair == "Cloud")
        pairs[pair] = methods
        curve, matched, samples = curves(pair, methods, expected)
        curves_all.extend(curve)
        summary.extend(matched)
        details.extend(samples)
        lines += [f"## {pair} comparison", "", f"Validation-selected primary model — `{primary}`.", "",
                  "| Method | Reviewed | Accepted | Errors | Accuracy | Macro-F1 | AURC |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in matched:
            if r["leafy_budget"]:
                lines.append(f"| {r['method']} | {r['reviewed']} | {r['accepted']} | {r['errors']} | "
                             f"{pct(r['accuracy'])} | {pct(r['macro_f1'])} | {r['aurc']:.4f} |")
        lines.append("")
    lines += ["![Risk versus coverage](risk_coverage.png)", "",
              "[All budgets](matched.csv) · [All 90 coverage points](curves.csv) · [Ranked test predictions](predictions.csv)", "",
              "## Method", "",
              "- Retrieval alone uses the [paper's Eq. 4](https://doi.org/10.1109/ACCESS.2026.3662282) "
              "with cosine-similarity votes from five training neighbors. Best single uses validation accuracy.",
              "- Paper-inspired arbitration accepts confident agreement. For disagreement or either confidence "
              "below 0.80, average second-pass probabilities weighted by each agent's smoothed overall validation "
              "accuracy. This deterministic adaptation replaces the paper's LLM judge. CNNs use alternate views "
              "and cloud agents use guided replies.",
              "- Rank by descending confidence for the baselines. Leafy ranks deferrals last, then by increasing "
              "risk within each group. When a budget forces a deferred case to be answered, use the primary's "
              "original prediction. Break ties by image blob ID. AURC averages risk at all 90 nonempty coverages. "
              "The chart zooms to 50–100% coverage. CSV budgets include 0%, 10%, 20%, 30% and the native deferrals.",
              "- The experiment is exploratory. Small, repeatedly inspected test sets limit generalization.", ""]
    out.mkdir(parents=True, exist_ok=True)
    if not cloud:
        lines += ["The cloud and timing sections will appear after both second-opinion experiments finish."]
    if cloud:
        lines += ["- No retrieval uses the paper-inspired rule with new second opinions without neighbors. "
                  "Its trigger and scores use no retrieval. No prompt evidence uses these same new answers "
                  "with Leafy's original selection, downstream retrieval rules and frozen validation cutoff. "
                  "The two prompt conditions were run at different times, so model drift is possible.", "",
                  "## Measured API time per image", "",
                  "Successful uncached requests include network time and in-request retries. Quota pauses "
                  "between runs, preprocessing and cache hits are excluded. Earlier untimed calls are omitted. "
                  "These are per-provider measurements, not end-to-end latency.", "",
                  "[Download timing summary](latency.csv)", "",
                  "| Model | Phase | Measured | Mean (s) | Median (s) | p95 (s) |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        times = timings()
        for r in times:
            stats = " | ".join("N/A" if r[k] is None else f"{r[k]:.2f}" for k in ("mean_s","median_s","p95_s"))
            lines.append(f"| {r['model']} | {r['phase']} | {r['measured']} | {stats} |")
        write(out, "latency.csv", times)
    write(out, "matched.csv", summary)
    write(out, "curves.csv", curves_all)
    write(out, "predictions.csv", details)
    draw(out, curves_all, pairs)
    (out / "README.md").write_text("\n".join(lines).rstrip()+"\n", encoding="utf-8")


if __name__ == "__main__":
    build()
