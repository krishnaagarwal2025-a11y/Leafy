"""Offline demonstration showcasing agreement, revision, and deferral cases.

Reads only committed manifests, saved retrieval records, CNN re-evaluation
outputs, and cached VLM answers. Makes zero network or API calls.
"""

import argparse
import csv
import json
from pathlib import Path

from leafy import LABELS
from leafy.agents import GEMINI, GROQ, parse_answer

RESULTS = Path("results")
DEFAULT_CASES = (
    ("Agreement", "healthy/34e38d75a90a9fad7962a9401dd650e639fd7bcc.jpg"),
    ("Corrected revision", "healthy/56b52de779041eeb4fc4e5251efeb5c2968eb0a9.jpg"),
    ("Deferred human review", "black_rot/53b421231a1e8fc94e6a6904b32d3d8f6eefc4f6.jpg"),
)


def _load_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return {row["path"]: row for row in csv.DictReader(file)}


def _fmt_scores(probs, top=3):
    items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:top]
    return ", ".join(f"`{k}`: {v:.3f}" for k, v in items)


def load_case(title, path, snapshot, neighbors, decisions, evidence, trust, keys):
    nbr = neighbors[path]
    dec = decisions[path]
    ev = evidence[path]
    support = {k: v for k, v in ev["support"].items() if v > 0}
    support_sorted = sorted(support.items(), key=lambda kv: kv[1], reverse=True)
    record = {
        "title": title,
        "path": path,
        "split": dec["split"],
        "true_label": dec["true_label"],
        "eff": dec["efficientnet_b0"],
        "res": dec["resnet18"],
        "eff_trust": trust["efficientnet_b0"][dec["efficientnet_b0"]]["trust"],
        "res_trust": trust["resnet18"][dec["resnet18"]]["trust"],
        "initial": dec["initial"],
        "status": dec["status"],
        "risk": float(dec["risk"]),
        "revisit": ev["revisit"],
        "action": dec["action"],
        "final": dec["final"] or "(deferred to human review)",
        "support": support_sorted,
        "neighbors": nbr["neighbors"],
        "cnn_eff_probs": json.loads(dec["efficientnet_b0_scores"]) if "efficientnet_b0_scores" in dec else None,
        "eff_views": ev.get("efficientnet_b0_views"),
        "res_views": ev.get("resnet18_views"),
        "models": {},
    }
    for model in (GEMINI, GROQ):
        record["models"][model] = parse_answer(snapshot[keys[path][model]])
    return record


def render_markdown(cases, cloud_complete=False):
    lines = [
        "# Leafy Case-Study Demonstration",
        "",
        "Three verified test-set examples from the completed **6-class CNN selective re-evaluation**",
        "(`efficientnet_b0` primary + `resnet18`, training-only CLIP ViT-B/32 + FAISS retrieval),",
        "annotated with the cached zero-shot cloud VLM predictions and rationales (`gemini-helium` and `qwen/qwen3.8-27b`).",
        "",
        "Reproduce offline (no API keys required):",
        "",
        "```powershell",
        "python -m leafy.demo",
        "python -m leafy.demo --output results/demo/README.md",
        "```",
        "",
    ]
    if not cloud_complete:
        lines += [
            "> **Status note:** Full paired cloud selective re-evaluation awaits the remaining `gemini-helium`",
            "> first-pass images. Actions, risk scores, and trust values below come from the completed CNN controller;",
            "> cloud model scores and rationales are their cached first-pass outputs on the exact same test images.",
            "",
        ]
    for i, c in enumerate(cases, 1):
        lines += [
            f"## {i}. {c['title']}",
            "",
            f"- **Image (`{c['split']}`):** `{c['path']}`",
            f"- **Ground truth:** `{c['true_label']}`",
            f"- **CNN first pass:** `efficientnet_b0` → `{c['eff']}` (val trust `{c['eff_trust']:.3f}`), "
            f"`resnet18` → `{c['res']}` (val trust `{c['res_trust']:.3f}`)",
            f"- **Controller:** status `{c['status']}` · revisited `{c['revisit']}` · risk `{c['risk']:.4f}` · "
            f"action **`{c['action']}`** · initial `{c['initial']}` → final **`{c['final']}`**",
            f"- **Weighted retrieval support:** "
            + ", ".join(f"`{k}`: {v:.3f}" for k, v in c["support"]),
            "",
            "### Retrieved Training Neighbors (Top-5, CLIP ViT-B/32 cosine similarity)",
            "",
            "| Rank | Label | Cosine similarity | Training image |",
            "| ---: | --- | ---: | --- |",
        ]
        for rank, n in enumerate(c["neighbors"], 1):
            lines.append(
                f"| {rank} | `{n['label']}` | {n['similarity']:.4f} | `{n['path']}` |"
            )
        lines += ["", "### Model Scores and Cloud Rationales", ""]
        if c["eff_views"]:
            avg_eff = {
                lbl: sum(v[lbl] for v in c["eff_views"]) / len(c["eff_views"])
                for lbl in LABELS
            }
            lines.append(f"- **`efficientnet_b0` re-eval mean:** {_fmt_scores(avg_eff)}")
        if c["res_views"]:
            avg_res = {
                lbl: sum(v[lbl] for v in c["res_views"]) / len(c["res_views"])
                for lbl in LABELS
            }
            lines.append(f"- **`resnet18` re-eval mean:** {_fmt_scores(avg_res)}")
        for model in (GEMINI, GROQ):
            if model in c["models"]:
                m = c["models"][model]
                lines.append(
                    f"- **`{model}` (first pass):** `{m['predicted_label']}` "
                    f"(conf `{m['confidence']:.3f}`; top scores: {_fmt_scores(m['probabilities'])})"
                )
                lines.append(f"  - *Rationale:* {m['rationale']}")
            else:
                lines.append(f"- **`{model}`:** *(not yet cached)*")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional markdown file path to write the rendered demo.",
    )
    args = parser.parse_args(argv)
    snapshot = json.loads((RESULTS / "answers.json").read_text(encoding="utf-8"))
    keys = json.loads((RESULTS / "demo/cache_keys.json").read_text(encoding="utf-8"))
    queries = json.loads((RESULTS / "artifacts/retrieval/neighbors.json").read_text(encoding="utf-8"))
    neighbors = {q["path"]: q for q in queries}
    decisions = _load_csv(RESULTS / "artifacts/reevaluation/decisions.csv")
    evidence = {
        c["path"]: c
        for c in json.loads(
            (RESULTS / "artifacts/reevaluation/evidence.json").read_text(encoding="utf-8")
        )
    }
    trust = json.loads((RESULTS / "artifacts/trust/profiles.json").read_text(encoding="utf-8"))
    cases = [
        load_case(title, path, snapshot, neighbors, decisions, evidence, trust, keys)
        for title, path in DEFAULT_CASES
    ]
    cloud_complete = (RESULTS / "artifacts/agents/cloud/full/metrics.json").exists()
    text = render_markdown(cases, cloud_complete=cloud_complete)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote demo report to {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
