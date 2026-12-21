"""Render the comparison report from validated, held-out predictions."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from leafy import LABELS

TEAL, BLUE, INK = "#007b72", "#3658a1", "#172d42"
LABEL_NAMES = ["Healthy", "Black rot", "Rust", "Scab", "Powdery\nmildew", "Alternaria\nleaf spot"]


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=.25, facecolor="white")
    plt.close(fig)


def draw(tables, matrices, out):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    models = tables["models"]
    x = np.arange(len(models))
    for dx, key, label, color in [(-.18, "accuracy", "Accuracy", BLUE), (.18, "macro_f1", "Macro-F1", TEAL)]:
        scores = [r[key] for r in models]
        bars = ax.bar(x + dx, scores, .34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{s:.1%}" for s in scores], padding=4)
    ax.set(xticks=x, xticklabels=[r["model"] for r in models], ylim=(0, 1.12))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    ax.set_title("First-pass performance  /  90 test images", loc="left", weight="bold", pad=20)
    ax.legend(ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    save(fig, out / "models.png")

    fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
    values = np.array([[r[k] for k in LABELS] for r in tables["class_f1"]])
    ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set(xticks=range(6), xticklabels=LABEL_NAMES, yticks=x, yticklabels=list(matrices))
    ax.set_title("F1 by class  /  15 test images per class", loc="left", weight="bold", pad=14)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:.1%}", ha="center", va="center", color="white" if v > .62 else INK)
    save(fig, out / "class_f1.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for ax, (name, matrix) in zip(axes.flat, matrices.items()):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=15)
        ax.set(xticks=range(6), xticklabels=LABEL_NAMES, yticks=range(6), yticklabels=LABEL_NAMES)
        ax.tick_params(labelsize=8)
        plt.setp(ax.get_xticklabels(), rotation=32, ha="right")
        ax.set_title(name, weight="bold")
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v >= 9 else INK)
    fig.suptitle("Test counts  /  rows show true labels, columns show predictions", weight="bold")
    save(fig, out / "confusion.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, pair in zip(axes, ("CNN", "Cloud")):
        records = [r for r in tables["ablations"] if r["pair"] == pair]
        y = np.arange(len(records))
        for offset, key, name, color in [(-.16, "after", "Accepted accuracy", BLUE),
                                         (.16, "coverage", "Coverage", TEAL)]:
            vals = [np.nan if r[key] is None else r[key] for r in records]
            bars = ax.barh(y + offset, vals, .29, color=color, label=name)
            ax.bar_label(bars, labels=[f"{v:.1%}" for v in vals], padding=3, fontsize=8)
        ax.set(yticks=y, yticklabels=[r["variant"] for r in records], xlim=(0, 1.23))
        ax.set_title(pair + " pair", weight="bold")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks([0, .25, .5, .75, 1])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    save(fig, out / "ablations.png")


def render(tables, matrices, out):
    out.mkdir(parents=True, exist_ok=True)
    draw(tables, matrices, out)
    lines = ["# Leafy evaluation", "",
             "All comparisons use the same 90 test leaves, 15 per class. The primary model and risk "
             "cutoffs use validation data only. Repeated inspection makes these exploratory results. "
             "An independent holdout is still needed.", ""]
    sections = [
        ("models", "First-pass models", "Precision and recall are macro averages over six labels.",
         ["model", "accuracy", "precision", "recall", "macro_f1"]),
        ("class_f1", "F1 by diagnosis", "The last two columns are the added diseases.",
         ["model", *LABELS]),
        ("expansion", "Disease expansion", "CNN training with four versus six labels on the same "
         "60 original-class test images. Change is six-class minus four-class accuracy. "
         "There is no four-label cloud experiment.", ["model", "shared_n", "four_class", "six_class", "change"]),
        ("detectors", "Shared errors", "A shared error is an incorrect agreement. The matched comparison "
         "uses the majority rule's flag count for evaluation only. A dash means an undefined rate.",
         ["pair", "rule", "agreements", "shared_errors", "flagged", "errors_caught",
          "correct_agreements_flagged", "flag_precision", "shared_error_recall"]),
        ("ablations", "Selective review", "Before and after accuracy use each variant's accepted subset. "
         "Common columns compare the variant with the full controller on their intersection. "
         "Read accuracy alongside coverage. CSV files include revision counts and cutoffs.",
         ["pair", "variant", "coverage", "before", "after", "macro_f1", "common_n", "common_variant", "common_full"])]
    for key, title, description, fields in sections:
        records = tables[key]
        with (out / (key + ".csv")).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        lines += ["## " + title, "", description, "", f"[Download CSV]({key}.csv)", ""]
        if key in ("models", "class_f1", "ablations"):
            lines += [f"![{title}]({key}.png)", ""]
        lines += ["| " + " | ".join(k.replace("_", " ").capitalize() for k in fields) + " |",
                  "|" + "---|" * len(fields)]
        def display(k, v):
            if v is None:
                return "—"
            if k == "change":
                return f"{100*v:+.2f} pp"
            return f"{v:.2%}" if isinstance(v, float) else str(v)
        for r in records:
            lines.append("| " + " | ".join(display(k, r[k]) for k in fields) + " |")
        lines.append("")
    lines += ["### How to interpret the variants", "",
              "- **No class trust** sets class trust to one in scoring and gating.",
              "- **No retrieval score** removes the 20% neighbor score. Selection, prompts and corroboration still use retrieval.",
              "- **Majority gate only** flags every competing majority without the risk or trust filter.",
              "- **First scores only** substitutes the initial probabilities for each second-pass view while keeping the decision rules.",
              "- **Primary alone** uses the validation-selected model on all test images without review or deferral.", "",
              "The replay holds the selected cases and stored responses fixed. Each scoring variant recalculates "
              "the validation cutoff. These are decision-rule ablations. They cannot measure how different "
              "prompts would have changed the models' responses.", "",
              "## Confusion matrices", "", "![Test confusion matrices](confusion.png)", "",
              "[Paired metrics and calibration](../artifacts/agents/cloud/full/metrics.json)"]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
