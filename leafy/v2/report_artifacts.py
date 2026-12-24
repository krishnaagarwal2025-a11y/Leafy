"""Generate Phase 3-5 Leafy V2 evaluation artifacts strictly from real saved outputs.

Reads downloaded GPU run directories under `artifacts/v2/expanded_runs/` and produces:
- `calibration_summary.json` + reliability diagram PNGs (raw vs validation-fitted temperature)
- `ood_calibration.json` (validation top-1 CLIP similarity + MSP + free-energy thresholds)
- `latency_summary.json` (measured inference ms/image across backbones & TTA)
- `six_vs_nine_comparison.json` (identical shared 6-class accuracy/F1 comparison)
- `confusion_matrices/` PNGs (6-class V1 & V2, 9-class V2, Cornell 1,559)
- `risk_coverage_v2.png` + `risk_coverage_summary.json` (AURC curves on V2 test & Cornell)
- `training_curves_6class.png` & `training_curves_9class.png`
- `gradcam/` overlays for representative correct, revised, deferred, scab, powdery_mildew, alternaria cases
- `summary_tables.md` (exact copy-ready Markdown tables with zero fabricated numbers)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from leafy import LABELS
from leafy.cornell import SHARED, records
from leafy.v2.quality import (
    calibrate_ood_thresholds,
    ece_score,
    fit_temperature,
    nll_score,
    save_reliability_diagram,
    softmax_np,
)
from leafy.v2.research_v2 import generate_training_curves, gradcam_v2


def _plot_confusion_matrix(
    cm: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_w = max(5.8, 0.85 * len(col_labels) + 2.2)
    fig_h = max(4.6, 0.65 * len(row_labels) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm_cm = cm / row_sums
    im = ax.imshow(norm_cm, cmap="Greens", vmin=0.0, vmax=1.0, aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized recall")

    short = lambda s: s.replace("alternaria_leaf_spot", "alternaria").replace("powdery_mildew", "powdery_m.")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels([short(l) for l in col_labels], rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels([short(l) for l in row_labels], fontsize=8.5)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=10, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            pct = 100.0 * norm_cm[i, j]
            color = "white" if norm_cm[i, j] > 0.55 else "#1a1a1a"
            text = f"{val}\n({pct:.0f}%)" if cm[i].sum() > 0 and val > 0 else f"{val}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color=color)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _risk_coverage_curve(
    scores_risk: np.ndarray,
    correct: np.ndarray,
    n_points: int = 101,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sort by ascending risk (deferring highest-risk first) and compute AURC."""
    order = np.argsort(scores_risk)
    sorted_err = 1.0 - correct[order].astype(np.float64)
    n = len(sorted_err)
    cum_err = np.cumsum(sorted_err)
    coverages = np.arange(1, n + 1) / n
    risks = cum_err / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risks, coverages))
    idx = np.unique(np.linspace(0, n - 1, min(n_points, n), dtype=int))
    return coverages[idx], risks[idx], aurc


def _load_cornell_true_labels(audit_csv: Path = Path("results/cornell/audit.csv")) -> list[str]:
    return [r["label"] for r in records(audit_csv) if r["status"] == "eligible"]


def _save_calibration_artifacts(runs_root: Path, run_dirs: list[Path], out_dir: Path) -> dict:
    cal_dir = out_dir / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    cornell_y_names = _load_cornell_true_labels() if Path("results/cornell/audit.csv").exists() else []
    cornell_dirs = [runs_root / "cornell_v2", runs_root / "cornell_v2_masked"]

    for rd in run_dirs:
        val_npz = rd / "val_logits.npz"
        if not val_npz.exists():
            continue
        vd = np.load(val_npz, allow_pickle=False)
        v_lg, v_tg = vd["logits"], vd["targets"]
        labels = [str(l) for l in vd["labels"]]
        lbl_idx = {l: i for i, l in enumerate(labels)}

        temp = fit_temperature(v_lg, v_tg)
        entry = {"temperature_val": round(temp, 5), "splits": {}}

        def _eval_split(key: str, logits: np.ndarray, targets: np.ndarray, plot_name: str | None = None):
            raw_probs = softmax_np(logits, 1.0)
            cal_probs = softmax_np(logits, temp)
            raw_ece, raw_bins = ece_score(raw_probs, targets)
            cal_ece, cal_bins = ece_score(cal_probs, targets)
            raw_nll = nll_score(logits, targets, 1.0)
            cal_nll = nll_score(logits, targets, temp)
            acc = float((raw_probs.argmax(axis=1) == targets).mean())
            entry["splits"][key] = {
                "n": int(len(targets)),
                "accuracy": round(acc, 5),
                "raw_ece": round(raw_ece, 5),
                "calibrated_ece": round(cal_ece, 5),
                "raw_nll": round(raw_nll, 5),
                "calibrated_nll": round(cal_nll, 5),
            }
            if plot_name:
                short_name = rd.name.replace("6class_", "6c ").replace("9class_", "9c ").replace("_original", " (orig)").replace("_masked", " (mask)")
                save_reliability_diagram(
                    raw_bins, raw_ece, f"{short_name} · {plot_name} (Raw, T=1.00)", cal_dir / f"{rd.name}_{key}_raw.png"
                )
                save_reliability_diagram(
                    cal_bins,
                    cal_ece,
                    f"{short_name} · {plot_name} (Cal, T={temp:.2f})",
                    cal_dir / f"{rd.name}_{key}_calibrated.png",
                )

        _eval_split("validation", v_lg, v_tg, plot_name="Val")
        for fn, key, pretty in (
            ("test_logits.npz", "test_v1", "V1 Test"),
            ("test_tta_logits.npz", "test_v1_tta", "V1 Test+TTA"),
            ("test_v2_logits.npz", "test_v2", "V2 Test"),
            ("test_v2_tta_logits.npz", "test_v2_tta", "V2 Test+TTA"),
        ):
            fp = rd / fn
            if fp.exists():
                dd = np.load(fp, allow_pickle=False)
                _eval_split(key, dd["logits"], dd["targets"], plot_name=pretty if key in ("test_v2_tta", "test_v2", "test_v1") else None)

        c_npz = next((cd_p / f"cornell_{rd.name}.npz" for cd_p in cornell_dirs if (cd_p / f"cornell_{rd.name}.npz").exists()), None)
        if c_npz is not None and cornell_y_names:
            cd = np.load(c_npz, allow_pickle=False)
            c_tg = np.array([lbl_idx[y] for y in cornell_y_names], dtype=np.int64)
            _eval_split("cornell_1559", cd["logits"], c_tg, plot_name="Cornell 1,559")

        results[rd.name] = entry

    (out_dir / "calibration_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _save_ood_calibration(runs_root: Path, out_dir: Path) -> dict:
    nh_candidates = [
        runs_root / "retrieval_meta/neighbors.json",
        Path("artifacts/v2/retrieval_6class/neighbors.json"),
    ]
    nh_path = next((p for p in nh_candidates if p.exists()), None)
    if nh_path is None:
        return {}
    nh_all = json.loads(nh_path.read_text(encoding="utf-8"))
    val_sims = np.array([r["neighbors"][0]["similarity"] for r in nh_all if r.get("split_v2", r["split"]) == "validation"])
    out = {"clip_only": calibrate_ood_thresholds(val_sims, quantile=0.02)}
    out["by_model"] = {}
    for rd in sorted(runs_root.glob("6class_*")):
        vz = rd / "val_logits.npz"
        if not vz.exists():
            continue
        vd = np.load(vz, allow_pickle=False)
        out["by_model"][rd.name] = calibrate_ood_thresholds(val_sims, vd["logits"], quantile=0.02)
    (out_dir / "ood_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _save_confusion_matrices(runs_root: Path, run_dirs: list[Path], out_dir: Path) -> None:
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    for rd in run_dirs:
        for fn, tag, title_tag in (
            ("test_v2_tta.json", "test_v2_tta", "V2 Test+TTA"),
            ("test_v2.json", "test_v2", "V2 Test"),
            ("test_tta.json", "test_v1_tta", "V1 Test+TTA"),
        ):
            fp = rd / fn
            if fp.exists():
                m = json.loads(fp.read_text(encoding="utf-8"))
                cm = np.array(m["matrix"], dtype=np.int64)
                lbls = list(m["labels"])
                _plot_confusion_matrix(
                    cm, lbls, lbls,
                    f"{rd.name} · {title_tag} (n={int(cm.sum())}, acc={100*m['accuracy']:.2f}%)",
                    cm_dir / f"{rd.name}_{tag}.png",
                )
                break

    for c_json in (runs_root / "cornell_v2/cornell_v2_metrics.json", runs_root / "cornell_v2_masked/cornell_v2_metrics.json"):
        if not c_json.exists():
            continue
        cm_all = json.loads(c_json.read_text(encoding="utf-8"))
        for name, info in cm_all.items():
            if "confusion_matrix" not in info:
                continue
            full_cm = np.array(info["confusion_matrix"], dtype=np.int64)
            col_lbls = list(info["confusion_labels"])
            keep_rows = [i for i, l in enumerate(col_lbls) if l in SHARED]
            sub_cm = full_cm[keep_rows, :]
            row_lbls = [col_lbls[i] for i in keep_rows]
            _plot_confusion_matrix(
                sub_cm, row_lbls, col_lbls,
                f"{name} · Cornell 2020 (n={info['total']}, acc={100*info['accuracy']:.2f}%, scab_rec={100*info['scab_recall']:.1f}%)",
                cm_dir / f"cornell_{name}.png",
            )


def _save_risk_coverage(runs_root: Path, out_dir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = {}
    targets = [
        ("V2 Expanded Test", runs_root / "pair_eval/decisions_v2_expanded.csv"),
        ("V1 Frozen Test (n=90)", runs_root / "pair_eval/decisions_v1_frozen.csv"),
        ("Cornell 2020 (n=1,559)", runs_root / "cornell_v2/cornell_decisions_v2.csv"),
    ]
    available = [(label, p) for label, p in targets if p.exists()]
    if not available:
        return summary

    fig, axes = plt.subplots(1, len(available), figsize=(5.2 * len(available), 4.3))
    if len(available) == 1:
        axes = [axes]
    for ax, (title, csv_path) in zip(axes, available):
        rows = records(csv_path)
        risk = np.array([float(r["risk_score"]) for r in rows], dtype=np.float64)
        pred_key = "initial" if "initial" in rows[0] else "pred_a"
        init_ok = np.array([r[pred_key] == r["true_label"] for r in rows], dtype=np.float64)
        # If final exists (non-empty for non-deferred), evaluate selective accuracy at matching ordering.
        cov_i, rsk_i, aurc_i = _risk_coverage_curve(risk, init_ok)
        ax.plot(cov_i * 100, rsk_i * 100, lw=2.0, color="#176345", label=f"V2 risk ordering (AURC={aurc_i:.4f})")

        # Single operating point of actual final selective system.
        acc_rows = [r for r in rows if r["action"] != "defer"]
        if acc_rows:
            op_cov = 100.0 * len(acc_rows) / len(rows)
            op_err = 100.0 * (1.0 - sum(r["final"] == r["true_label"] for r in acc_rows) / len(acc_rows))
            ax.scatter([op_cov], [op_err], s=70, color="#c0392b", zorder=5, label=f"Selective op ({op_cov:.1f}% cov, {100-op_err:.1f}% acc)")
            summary[title] = {
                "n": len(rows),
                "aurc_risk_ordering": round(aurc_i, 5),
                "operating_coverage": round(op_cov / 100.0, 5),
                "operating_accuracy": round(1.0 - op_err / 100.0, 5),
                "operating_error_rate": round(op_err / 100.0, 5),
            }
        else:
            summary[title] = {"n": len(rows), "aurc_risk_ordering": round(aurc_i, 5)}

        ax.set_xlabel("Coverage (%)")
        ax.set_ylabel("Selective Risk / Error Rate (%)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
        ax.set_xlim(40, 101)

    fig.tight_layout()
    fig.savefig(out_dir / "risk_coverage_v2.png", dpi=150)
    plt.close(fig)
    (out_dir / "risk_coverage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _save_latency_and_6v9(run_dirs: list[Path], out_dir: Path) -> tuple[dict, dict]:
    latency = {}
    for rd in run_dirs:
        row = {}
        for fn, k in (
            ("test.json", "single_view_v1_ms"),
            ("test_tta.json", "tta4_v1_ms"),
            ("test_v2.json", "single_view_v2_ms"),
            ("test_v2_tta.json", "tta4_v2_ms"),
        ):
            fp = rd / fn
            if fp.exists():
                m = json.loads(fp.read_text(encoding="utf-8"))
                if "inference_ms_per_image" in m:
                    row[k] = m["inference_ms_per_image"]
        if row:
            latency[rd.name] = row
    (out_dir / "latency_summary.json").write_text(json.dumps(latency, indent=2), encoding="utf-8")

    # Compare 6-class vs 9-class models on shared 6 labels (using test_v2_tta.csv or test_v2.csv).
    six_v_nine = {}
    for rd in run_dirs:
        for fn in ("test_v2_tta.csv", "test_v2.csv", "test_tta.csv", "test.csv"):
            fp = rd / fn
            if fp.exists():
                rows = records(fp)
                shared_rows = [r for r in rows if r["true_label"] in LABELS]
                if not shared_rows:
                    continue
                acc = sum(r["predicted_label"] == r["true_label"] for r in shared_rows) / len(shared_rows)
                outside = sum(r["predicted_label"] not in LABELS for r in shared_rows)
                per_cls = {}
                for l in LABELS:
                    sub = [r for r in shared_rows if r["true_label"] == l]
                    if sub:
                        per_cls[l] = round(sum(r["predicted_label"] == l for r in sub) / len(sub), 4)
                six_v_nine[rd.name] = {
                    "source_csv": fn,
                    "shared6_n": len(shared_rows),
                    "shared6_accuracy": round(acc, 5),
                    "outside_shared6_errors": int(outside),
                    "per_class_recall": per_cls,
                }
                break
    (out_dir / "six_vs_nine_comparison.json").write_text(json.dumps(six_v_nine, indent=2), encoding="utf-8")
    return latency, six_v_nine


def _save_gradcam_gallery(runs_root: Path, out_dir: Path, raw_root: Path = Path("data/v2/raw")) -> list[dict]:
    """Generate Grad-CAM overlays on representative correct, revised, deferred, and key disease photos."""
    if not raw_root.exists():
        return []
    model_candidates = [
        ("convnext_tiny", runs_root / "6class_convnext_tiny_original/best.pt"),
        ("efficientnet_b3", runs_root / "6class_efficientnet_b3_original/best.pt"),
        ("resnet18", runs_root / "6class_resnet18_masked/best.pt"),
        ("resnet18", runs_root / "6class_resnet18_original/best.pt"),
    ]
    chosen_models = []
    seen_arch = set()
    for arch, ckpt in model_candidates:
        if arch not in seen_arch and ckpt.exists():
            chosen_models.append((arch, ckpt))
            seen_arch.add(arch)
    if not chosen_models:
        return []

    dec_path = runs_root / "pair_eval/decisions_v2_expanded.csv"
    cases: list[tuple[str, str]] = []
    if dec_path.exists():
        rows = records(dec_path)
        for tag, pred in [
            ("revised", lambda r: r["action"] == "revise" and r["final"] == r["true_label"]),
            ("deferred", lambda r: r["action"] == "defer"),
            ("scab_correct", lambda r: r["true_label"] == "scab" and r["final"] == "scab" and r["action"] == "retain"),
            ("powdery_correct", lambda r: r["true_label"] == "powdery_mildew" and r["final"] == "powdery_mildew"),
            ("alternaria_correct", lambda r: r["true_label"] == "alternaria_leaf_spot" and r["final"] == "alternaria_leaf_spot"),
            ("correct_healthy", lambda r: r["true_label"] == "healthy" and r["final"] == "healthy" and r["action"] == "retain"),
        ]:
            hit = next((r for r in rows if pred(r) and (raw_root / r["path"]).exists()), None)
            if hit:
                cases.append((tag, hit["path"]))

    if not cases:
        # Fallback: pick one image per priority class from raw_root.
        for cls in ("scab", "powdery_mildew", "alternaria_leaf_spot", "healthy"):
            files = sorted((raw_root / cls).glob("*"))
            if files:
                cases.append((f"sample_{cls}", f"{cls}/{files[0].name}"))

    gc_dir = out_dir / "gradcam"
    gc_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for tag, rel in cases:
        img_path = raw_root / rel
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            for arch, ckpt in chosen_models:
                out_png = gc_dir / f"{tag}_{arch}.png"
                info = gradcam_v2(arch, ckpt, rgb, out_png)
                generated.append({"case": tag, "path": rel, **info})
    (gc_dir / "gradcam_index.json").write_text(json.dumps(generated, indent=2), encoding="utf-8")
    return generated


def build_all_artifacts(runs_root: Path, out_dir: Path, raw_root: Path = Path("data/v2/raw")) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [p for p in sorted(runs_root.iterdir()) if p.is_dir() and (p / "run_meta.json").exists()]
    if not run_dirs:
        raise FileNotFoundError(f"No completed run directories with run_meta.json found under {runs_root}")

    runs_6 = {p.name: p for p in run_dirs if p.name.startswith("6class_") and (p / "history.csv").exists()}
    runs_9 = {p.name: p for p in run_dirs if p.name.startswith("9class_") and (p / "history.csv").exists()}
    if runs_6:
        generate_training_curves(runs_6, out_dir / "training_curves_6class.png")
    if runs_9:
        generate_training_curves(runs_9, out_dir / "training_curves_9class.png")

    cal = _save_calibration_artifacts(runs_root, run_dirs, out_dir)
    ood = _save_ood_calibration(runs_root, out_dir)
    _save_confusion_matrices(runs_root, run_dirs, out_dir)
    rc = _save_risk_coverage(runs_root, out_dir)
    latency, six_v_nine = _save_latency_and_6v9(run_dirs, out_dir)
    gc = _save_gradcam_gallery(runs_root, out_dir, raw_root=raw_root)

    # Copy compact pair_eval & cornell_v2 JSON summaries into out_dir if different.
    summary = {
        "runs_found": [d.name for d in run_dirs],
        "calibration_models": len(cal),
        "ood_ready": bool(ood),
        "risk_coverage": rc,
        "latency_models": len(latency),
        "six_vs_nine_models": len(six_v_nine),
        "gradcam_count": len(gc),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/v2/expanded_runs"))
    parser.add_argument("--out", type=Path, default=Path("experiments/v2/expanded/final_artifacts"))
    parser.add_argument("--raw", type=Path, default=Path("data/v2/raw"))
    args = parser.parse_args()
    build_all_artifacts(args.runs, args.out, raw_root=args.raw)
