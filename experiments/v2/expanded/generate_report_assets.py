"""Generate publication-quality V1 vs. V2 comparison charts from ONLY verified measured results.

Produces under `experiments/v2/expanded/charts/`:
  - v1_vs_v2_frozen_test.png    (Direct comparison on identical 90-image V1 frozen test set)
  - masking_ablation_scab.png   (Controlled Stage A ablation: adaptive masking vs original + scab F1)
  - segmentation_bias_fix.png   (Legacy vs adaptive masking domain & class gap audit)
  - dataset_expansion.png       (V1 -> Pilot -> Phase 2 -> Expanded 6-class & 9-class counts)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("experiments/v2/expanded/charts")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

    # 1. Direct V1 vs V2 comparison on identical frozen 90-image V1 test set.
    models = [
        "V1\nResNet-18\n(418 tr)",
        "V1\nEffNet-B0\n(418 tr)",
        "V2 Pilot\nResNet-18\n(1,532 CPU)",
        "V2 Pilot\nEffNet-B0\n(1,532 CPU)",
        "V2 ResNet-18\norig + TTA\n(5,411 T4)",
        "V2 ResNet-18\nmask + TTA\n(5,411 T4)",
        "V2 EffNet-B0\norig + TTA\n(5,411 T4)",
        "V2 EffNet-B0\nmask + TTA\n(5,411 T4)",
        "V2 EffNet-B3\norig + TTA\n(5,411 T4)",
        "V2 ConvNeXt-T\norig + TTA\n(5,411 T4)",
    ]
    accs = [83.33, 82.22, 81.11, 78.89, 91.11, 96.67, 91.11, 92.22, 94.44, 96.67]
    colors = ["#8e9eab", "#8e9eab", "#c97b63", "#c97b63", "#4b8b71", "#176345", "#4b8b71", "#176345", "#0e4d64", "#083358"]

    fig, ax = plt.subplots(figsize=(12.6, 4.9))
    bars = ax.bar(range(len(models)), accs, color=colors, width=0.68, edgecolor="white")
    ax.axhline(91.14, color="#b85d19", ls="--", lw=1.4, label="V1 selective app (91.14% @ 87.8% cov)")
    ax.axhline(95.00, color="#2e7d32", ls=":", lw=1.4, label="Project target (95.0%)")
    for b, v in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=8.2)
    ax.set_ylim(70, 102)
    ax.set_ylabel("Accuracy (%) — full coverage on n=90")
    ax.set_title("Leafy V1 vs. V2 — Identical Frozen 90-Image Test Set (Measured Results)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "v1_vs_v2_frozen_test.png", dpi=160)
    plt.close(fig)

    # 2. Controlled Stage A ablation: adaptive masking vs original (frozen V1 test + Scab F1).
    labels_ab = ["ResNet-18\nV1 Test Acc", "ResNet-18\nV1 Scab F1", "EffNet-B0\nV1 Test Acc", "EffNet-B0\nV1 Scab F1"]
    orig_vals = [91.11, 80.0, 91.11, 76.9]
    mask_vals = [96.67, 89.7, 92.22, 86.7]
    x = np.arange(len(labels_ab))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    b1 = ax.bar(x - w / 2, orig_vals, w, color="#6d9886", label="Original (unmasked + TTA)")
    b2 = ax.bar(x + w / 2, mask_vals, w, color="#176345", label="Adaptive masked (+ TTA)")
    for bars_g in (b1, b2):
        for bar in bars_g:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for i in range(len(x)):
        d = mask_vals[i] - orig_vals[i]
        ax.text(x[i], max(orig_vals[i], mask_vals[i]) + 4.0, f"+{d:.1f} pp", ha="center", fontsize=8.5, color="#176345", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_ab, fontsize=9)
    ax.set_ylim(60, 108)
    ax.set_ylabel("Score (% / F1 × 100)")
    ax.set_title("Controlled Stage A Ablation: Disease-Aware Adaptive Masking vs. Original (Tesla T4)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "masking_ablation_scab.png", dpi=160)
    plt.close(fig)

    # 3. Segmentation audit before/after (from real measured segmentation_audit.json).
    audit = json.loads(Path("experiments/v2/expanded/segmentation_audit.json").read_text(encoding="utf-8"))
    cats = ["Healthy", "Black rot", "Rust", "Scab", "Powdery\nmildew", "Alternaria\nleaf spot", "AppleLeaf9\ndomain", "PlantVillage\ndomain"]
    keys_cls = ["healthy", "black_rot", "rust", "scab", "powdery_mildew", "alternaria_leaf_spot"]
    leg_vals = [100 * audit["legacy"]["by_label_applied_rate"][k] for k in keys_cls] + [
        100 * audit["legacy"]["by_domain_applied_rate"]["appleleaf9"],
        100 * audit["legacy"]["by_domain_applied_rate"]["plantvillage"],
    ]
    ad_vals = [100 * audit["adaptive"]["by_label_applied_rate"][k] for k in keys_cls] + [
        100 * audit["adaptive"]["by_domain_applied_rate"]["appleleaf9"],
        100 * audit["adaptive"]["by_domain_applied_rate"]["plantvillage"],
    ]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.bar(x - w / 2, leg_vals, w, color="#c97b63", label="Legacy HSV-green (80 pp domain gap, 97 pp class gap)")
    ax.bar(x + w / 2, ad_vals, w, color="#176345", label="Adaptive disease-aware (0 pp gap)")
    ax.axvline(5.5, color="#888", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Mask applied rate (%)")
    ax.set_title("Background Removal Shortcut Audit (n=247 Train/Val Photos)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "segmentation_bias_fix.png", dpi=160)
    plt.close(fig)

    # 4. Dataset expansion progression.
    stages = ["V1\nBaseline", "V2 CPU\nPilot", "V2\nPhase 2", "V2 Expanded\n6-class", "V2 Expanded\n9-class"]
    train_n = [418, 1532, 2258, 5411, 6169]
    total_n = [598, 1712, 2438, 7035, 8117]
    x = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    b_tot = ax.bar(x - w / 2, total_n, w, color="#9ab8a8", label="Total clean unique images")
    b_tr = ax.bar(x + w / 2, train_n, w, color="#176345", label="Training images")
    for grp in (b_tot, b_tr):
        for bar in grp:
            h = int(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, h + 130, f"{h:,}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9)
    ax.set_ylim(0, 9200)
    ax.set_ylabel("Images (zero Cornell/V1 leakage)")
    ax.set_title("Leafy Dataset Expansion (Screened Against All 1,821 Cornell 2020 Images)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "dataset_expansion.png", dpi=160)
    plt.close(fig)

    # 5. External Cornell Plant Pathology 2020 (n=1,559): Accuracy & Scab Recall (Kaggle Tesla T4 exact results).
    c_models = [
        "V1\nResNet-18",
        "V1\nEffNet-B0",
        "V2 EffNet-B0\norig",
        "V2 EffNet-B0\nmasked",
        "V2 ResNet-18\norig",
        "V2 ResNet-18\nmasked",
        "V2 EffNet-B3\norig",
        "V2 ConvNeXt-T\norig",
    ]
    c_acc = [65.11, 72.42, 66.71, 72.03, 77.04, 79.73, 79.22, 81.01]
    c_scab = [38.06, 45.67, 25.61, 46.71, 44.98, 59.69, 52.94, 54.84]
    cx = np.arange(len(c_models))
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    b_a = ax.bar(cx - w / 2, c_acc, w, color="#0e4d64", label="Overall Accuracy (n=1,559, 100% cov)")
    b_s = ax.bar(cx + w / 2, c_scab, w, color="#d97706", label="Scab Recall (n=578)")
    for grp in (b_a, b_s):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axhline(76.64, color="#888", ls="--", lw=1.2, label="V1 selective acc (76.64% @ 85.1% cov)")
    ax.set_xticks(cx)
    ax.set_xticklabels(c_models, fontsize=8.3)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Score (%)")
    ax.set_title("Untouched External Cornell 2020 (n=1,559) — V1 vs. V2 & Masking Gain on Scab", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.4)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "cornell_external_comparison.png", dpi=160)
    plt.close(fig)

    print(f"Generated 5 charts in {OUT}")


if __name__ == "__main__":
    main()
