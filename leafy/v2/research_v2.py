"""Phase 4 & 5: Expanded CLIP/FAISS retrieval, V2 trust, improved consensus failure detection,
evidence-guided selective re-evaluation, Cornell external evaluation, Grad-CAM, and plots.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.data import ROOT
from leafy.v2.quality import (
    calibrate_ood_thresholds,
    ece_score,
    fit_temperature,
    nll_score,
    save_reliability_diagram,
    softmax_np,
    tta_views,
)


def detect_consensus_v2(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    neighbors: list[dict],
    labels: tuple[str, ...],
    trust_a: dict,
    trust_b: dict,
    *,
    temp_sim: float = 0.05,
    entropy_th: float = 0.45,
    support_th: float = 0.55,
    div_th: float = 0.06,
) -> dict:
    """Upgraded consensus failure detector combining retrieval, trust, entropy, and JS divergence.

    Catches shared errors missed by hard unweighted majority-vote conflict:
    1. Classic competing neighbor majority (>=3/5 votes for a different class)
    2. Similarity-weighted retrieval support below `support_th`
    3. High Jensen-Shannon divergence between the two models despite same argmax
    4. High predictive entropy or low class-specific validation trust
    """
    idx_a, idx_b = int(probs_a.argmax()), int(probs_b.argmax())
    lbl_a, lbl_b = labels[idx_a], labels[idx_b]
    sims = np.array([h["similarity"] for h in neighbors], dtype=np.float64)
    sw = np.exp((sims - sims.max()) / temp_sim)
    sw /= sw.sum()
    support = {l: 0.0 for l in labels}
    for h, w in zip(neighbors, sw):
        if h["label"] in support:
            support[h["label"]] += float(w)

    votes = Counter(h["label"] for h in neighbors)
    top_alt, top_cnt = votes.most_common(1)[0]
    majority = top_alt if top_cnt > len(neighbors) / 2 else None

    # Normalized entropy of averaged probabilities.
    p_avg = 0.5 * (probs_a + probs_b)
    p_clip = np.clip(p_avg, 1e-12, 1.0)
    ent_norm = float(-(p_clip * np.log(p_clip)).sum() / math.log(len(labels)))

    # Jensen-Shannon divergence between model probability distributions.
    pa = np.clip(probs_a, 1e-12, 1.0)
    pb = np.clip(probs_b, 1e-12, 1.0)
    js_div = float(0.5 * (np.sum(pa * np.log(pa / p_clip)) + np.sum(pb * np.log(pb / p_clip))))

    agreement = lbl_a == lbl_b
    orig_status = (
        "disagreement"
        if not agreement
        else ("review" if (majority and majority != lbl_a) else "unflagged_agreement")
    )

    sup_init = support.get(lbl_a, 0.0)
    sup_alt = max((v for k, v in support.items() if k != lbl_a), default=0.0)
    min_trust = min(trust_a[lbl_a]["trust"], trust_b[lbl_b]["trust"])
    max_sim = float(sims.max())

    # Continuous shared-error risk score (calibrated strictly on validation!).
    risk_score = (
        0.40 * (1.0 - sup_init)
        + 0.25 * ent_norm
        + 0.20 * (1.0 - float(p_avg[idx_a]))
        + 0.10 * min(1.0, js_div * 4.0)
        + 0.05 * (1.0 - min_trust)
    )
    if majority and majority != lbl_a:
        risk_score = max(risk_score, 0.55 + 0.35 * sup_alt)

    reasons = []
    if agreement:
        if majority and majority != lbl_a:
            reasons.append("neighbor_majority_conflict")
        if sup_init < support_th:
            reasons.append("low_retrieval_support")
        if ent_norm >= entropy_th:
            reasons.append("high_entropy")
        if js_div >= div_th:
            reasons.append("model_js_divergence")

    return {
        "agreement": agreement,
        "original_status": orig_status,
        "majority_label": majority,
        "support": support,
        "support_initial": sup_init,
        "support_alt": sup_alt,
        "entropy_norm": ent_norm,
        "js_div": js_div,
        "max_sim": max_sim,
        "min_trust": min_trust,
        "risk_score": float(risk_score),
        "flag_reasons": reasons,
    }


def trust_profile_generic(rows: list[dict], labels: tuple[str, ...]) -> dict:
    """Validation-only Laplace-smoothed class precision per predicted class."""
    counts = {l: {"correct": 0, "predicted": 0} for l in labels}
    for r in rows:
        p = r["predicted_label"]
        counts[p]["predicted"] += 1
        counts[p]["correct"] += int(p == r["true_label"])
    return {
        l: {**c, "trust": (c["correct"] + 1) / (c["predicted"] + 2)}
        for l, c in counts.items()
    }


def build_clip_index(manifest_path: Path, out_dir: Path, split_col: str = "split", batch_size: int = 32):
    """Build CLIP ViT-B/32 + FAISS training-only index for an expanded V2 manifest."""
    import faiss
    from leafy.retrieval import encode, search

    rows = records(manifest_path)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r.get("split_v2", r["split"]) == "validation"]
    test_v1 = [r for r in rows if r["split"] == "test"]
    test_v2_only = [r for r in rows if r["split"] == "test_v2"]

    print(f"Encoding CLIP embeddings: train={len(train_rows)}, val={len(val_rows)}, test_v1={len(test_v1)}, test_v2_extra={len(test_v2_only)}", flush=True)
    tr_vecs = encode([ROOT / "raw" / r["path"] for r in train_rows], batch_size=batch_size)
    index = faiss.IndexFlatIP(tr_vecs.shape[1])
    index.add(tr_vecs)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "clip_train.npy", tr_vecs)
    faiss.write_index(index, str(out_dir / "train.faiss"))
    (out_dir / "training.json").write_text(json.dumps(train_rows, indent=2), encoding="utf-8")

    queries = val_rows + test_v1 + test_v2_only
    q_vecs = encode([ROOT / "raw" / r["path"] for r in queries], batch_size=batch_size)
    hits = search(index, train_rows, q_vecs, 5)
    records_out = []
    for r, nh in zip(queries, hits):
        records_out.append(
            {
                "path": r["path"],
                "split": r["split"],
                "split_v2": r.get("split_v2", r["split"]),
                "true_label": r["label"],
                "neighbors": nh,
            }
        )
    (out_dir / "neighbors.json").write_text(json.dumps(records_out, indent=2), encoding="utf-8")
    print(f"Saved V2 CLIP/FAISS index ({index.ntotal} train) and {len(records_out)} queries to {out_dir}")


def gradcam_v2(model_name: str, ckpt_path: Path, image: Image.Image, out_path: Path, size: int = 224):
    """Generate Grad-CAM overlay for any supported V2 fine-tuned CNN backbone."""
    import torch
    from torchvision import transforms as T
    from torchvision.transforms.functional import to_pil_image
    from leafy.inference import gradcam, overlay
    from leafy.v2.segment import FILL
    from leafy.v2.train import build_backbone

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    labels = ck["config"]["labels"]
    sz = ck["config"].get("size", size)
    net, _, _, target_layer = build_backbone(model_name, len(labels), pretrained=False)
    net.load_state_dict(ck["model"])
    net.eval().to(device)

    feats = {}
    def fwd_hook(_, __, output):
        feats["act"] = output

    handle = target_layer.register_forward_hook(fwd_hook)
    padded = ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"), (sz, sz), color=FILL)
    x = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])(padded)[None].to(device)
    x.requires_grad_(False)
    try:
        with torch.enable_grad():
            logits = net(x)
            act = feats["act"]
            target = int(logits.argmax(dim=1).item())
            heat = gradcam(act, logits[0, target], (sz, sz))
    finally:
        handle.remove()

    blended = overlay(padded, heat, opacity=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blended.save(out_path)
    probs = logits.detach().softmax(dim=1)[0].cpu().tolist()
    return {"model": model_name, "prediction": labels[target], "confidence": probs[target], "out": str(out_path)}


def generate_training_curves(run_dirs: dict[str, Path], out_path: Path):
    """Plot validation/train loss, accuracy, and macro-F1 curves for completed V2 runs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for name, d in run_dirs.items():
        hfile = d / "history.csv"
        if not hfile.exists():
            continue
        hist = records(hfile)
        ep = [int(r["epoch"]) for r in hist]
        axes[0].plot(ep, [float(r["val_loss"]) for r in hist], marker="o", label=f"{name} val")
        axes[0].plot(ep, [float(r["train_loss"]) for r in hist], ls="--", alpha=0.55)
        axes[1].plot(ep, [100 * float(r["val_acc"]) for r in hist], marker="o", label=name)
        axes[2].plot(ep, [100 * float(r["val_macro_f1"]) for r in hist], marker="o", label=name)
    for ax, title, yl in [
        (axes[0], "Loss (solid=val, dashed=train)", "Cross-entropy loss"),
        (axes[1], "Validation Accuracy", "Accuracy (%)"),
        (axes[2], "Validation Macro-F1 (checkpoint metric)", "Macro-F1 (%)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_pair_v2(
    run_a: Path,
    run_b: Path,
    retrieval_dir: Path,
    out_dir: Path,
    cornell_dir: Path | None = None,
):
    """Evaluate a pair of V2 trained CNNs with trust, upgraded consensus detector, and selective review."""
    from sklearn.metrics import accuracy_score, f1_score

    out_dir.mkdir(parents=True, exist_ok=True)
    neighbors_all = json.loads((retrieval_dir / "neighbors.json").read_text(encoding="utf-8"))
    by_path_nh = {r["path"]: r for r in neighbors_all}

    def load_preds(run_dir: Path, name: str):
        out = {}
        for fn in ("validation.csv", "test.csv", "test_v2.csv"):
            fp = run_dir / fn
            if not fp.exists():
                continue
            for r in records(fp):
                probs = json.loads(r["probabilities"])
                out[r["path"]] = {
                    **r,
                    "probs_dict": probs,
                    "model": name,
                }
        return out

    meta_a = json.loads((run_a / "run_meta.json").read_text(encoding="utf-8"))
    meta_b = json.loads((run_b / "run_meta.json").read_text(encoding="utf-8"))
    labels = tuple(meta_a["labels"])
    assert tuple(meta_b["labels"]) == labels, "Model pair label mismatch"

    name_a = f"{meta_a['model']}_{meta_a['mode']}"
    name_b = f"{meta_b['model']}_{meta_b['mode']}"
    preds_a = load_preds(run_a, name_a)
    preds_b = load_preds(run_b, name_b)

    # Validation-only trust & temperature scaling!
    val_paths = [r["path"] for r in neighbors_all if r.get("split_v2", r["split"]) == "validation" and r["path"] in preds_a and r["path"] in preds_b]
    trust_a = trust_profile_generic([preds_a[p] for p in val_paths], labels)
    trust_b = trust_profile_generic([preds_b[p] for p in val_paths], labels)
    acc_a_val = sum(preds_a[p]["predicted_label"] == preds_a[p]["true_label"] for p in val_paths) / len(val_paths)
    acc_b_val = sum(preds_b[p]["predicted_label"] == preds_b[p]["true_label"] for p in val_paths) / len(val_paths)
    primary = name_a if acc_a_val >= acc_b_val else name_b

    # Calibrate risk threshold STRICTLY on validation agreements.
    def score_case(p: str):
        pa = np.array([preds_a[p]["probs_dict"][l] for l in labels], dtype=np.float64)
        pb = np.array([preds_b[p]["probs_dict"][l] for l in labels], dtype=np.float64)
        nh = by_path_nh[p]["neighbors"]
        det = detect_consensus_v2(pa, pb, nh, labels, trust_a, trust_b)
        comb = {}
        for i, l in enumerate(labels):
            mscore = 0.5 * (pa[i] * trust_a[l]["trust"] + pb[i] * trust_b[l]["trust"])
            comb[l] = 0.8 * mscore + 0.2 * det["support"][l]
        cand = max(comb, key=comb.get)
        init = preds_a[p]["predicted_label"] if primary == name_a else preds_b[p]["predicted_label"]
        margin = comb[cand] - comb[init]
        revise = (cand != init) and (det["support"][cand] >= 0.60) and (margin >= 0.12)
        return {
            "path": p,
            "true_label": preds_a[p]["true_label"],
            "split": by_path_nh[p]["split"],
            "split_v2": by_path_nh[p].get("split_v2", by_path_nh[p]["split"]),
            "pred_a": preds_a[p]["predicted_label"],
            "pred_b": preds_b[p]["predicted_label"],
            "initial": init,
            "candidate": cand,
            "margin": round(margin, 5),
            "revise_eligible": revise,
            **det,
        }

    val_cases = [score_case(p) for p in val_paths]
    val_agree = [c for c in val_cases if c["agreement"]]
    # Choose risk threshold targeting ~88-92% coverage / high shared-error recall on validation!
    # Pick best threshold on validation agreements that maximizes F1 of flagging errors (bounded fp rate).
    best_th, best_val_score = 0.48, -1.0
    for th in np.linspace(0.25, 0.70, 46):
        flags = [c["risk_score"] >= th for c in val_agree]
        errs = [c["initial"] != c["true_label"] for c in val_agree]
        tp = sum(f and e for f, e in zip(flags, errs))
        fp = sum(f and not e for f, e in zip(flags, errs))
        fn = sum(not f and e for f, e in zip(flags, errs))
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        cov = 1.0 - (sum(flags) / max(1, len(val_cases)))
        if cov >= 0.85 and f1 > best_val_score:
            best_val_score = f1
            best_th = float(th)

    # Calibration & OOD thresholds from validation.
    val_sims = np.array([by_path_nh[p]["neighbors"][0]["similarity"] for p in val_paths])
    ood_th = calibrate_ood_thresholds(val_sims)

    def finalize_split(split_paths: list[str]):
        rows_out = []
        for p in split_paths:
            c = score_case(p)
            flagged = c["agreement"] and (c["original_status"] == "review" or c["risk_score"] >= best_th)
            if c["revise_eligible"] and (flagged or not c["agreement"]):
                action, final = "revise", c["candidate"]
            elif flagged or (not c["agreement"] and c["risk_score"] >= best_th):
                action, final = "defer", ""
            else:
                action, final = "retain", c["initial"]
            rows_out.append({**c, "flagged_v2": flagged, "action": action, "final": final})

        agree = [r for r in rows_out if r["agreement"]]
        errs = [r for r in agree if r["initial"] != r["true_label"]]
        orig_flag = [r for r in agree if r["original_status"] == "review"]
        new_flag = [r for r in agree if r["flagged_v2"]]
        acc_rows = [r for r in rows_out if r["action"] != "defer"]
        rev_rows = [r for r in rows_out if r["action"] == "revise"]
        y_acc = [r["true_label"] for r in acc_rows]
        p_acc = [r["final"] for r in acc_rows]
        p_init = [r["initial"] for r in acc_rows]
        return rows_out, {
            "total": len(rows_out),
            "accepted": len(acc_rows),
            "deferred": len(rows_out) - len(acc_rows),
            "coverage": round(len(acc_rows) / max(1, len(rows_out)), 5),
            "initial_acc_all": round(accuracy_score([r["true_label"] for r in rows_out], [r["initial"] for r in rows_out]), 5),
            "initial_acc_on_accepted": round(accuracy_score(y_acc, p_init), 5) if acc_rows else None,
            "final_acc_on_accepted": round(accuracy_score(y_acc, p_acc), 5) if acc_rows else None,
            "accepted_macro_f1": round(f1_score(y_acc, p_acc, labels=list(labels), average="macro", zero_division=0), 5) if acc_rows else None,
            "revised": len(rev_rows),
            "errors_fixed": sum(r["final"] == r["true_label"] for r in rev_rows),
            "correct_lost": sum(r["initial"] == r["true_label"] for r in rev_rows),
            "agreements": len(agree),
            "shared_errors": len(errs),
            "orig_detector_flagged": len(orig_flag),
            "orig_detector_caught": sum(r["initial"] != r["true_label"] for r in orig_flag),
            "orig_shared_error_recall": round(sum(r["initial"] != r["true_label"] for r in orig_flag) / len(errs), 5) if errs else None,
            "v2_detector_flagged": len(new_flag),
            "v2_detector_caught": sum(r["initial"] != r["true_label"] for r in new_flag),
            "v2_shared_error_recall": round(sum(r["initial"] != r["true_label"] for r in new_flag) / len(errs), 5) if errs else None,
            "v2_flag_precision": round(sum(r["initial"] != r["true_label"] for r in new_flag) / len(new_flag), 5) if new_flag else None,
        }

    test_v1_paths = [r["path"] for r in neighbors_all if r["split"] == "test" and r["path"] in preds_a and r["path"] in preds_b]
    test_v2_paths = [r["path"] for r in neighbors_all if r.get("split_v2") == "test" and r["path"] in preds_a and r["path"] in preds_b]

    report = {
        "pair": [name_a, name_b],
        "primary": primary,
        "risk_threshold_val": round(best_th, 4),
        "val_trust": {name_a: trust_a, name_b: trust_b},
        "ood_thresholds": ood_th,
        "validation": finalize_split(val_paths)[1],
    }
    if test_v1_paths:
        rows_v1, m_v1 = finalize_split(test_v1_paths)
        report["test_v1_frozen"] = m_v1
        write(out_dir / "decisions_v1_frozen.csv", rows_v1)
    if len(test_v2_paths) > len(test_v1_paths):
        rows_v2, m_v2 = finalize_split(test_v2_paths)
        report["test_v2_expanded"] = m_v2
        write(out_dir / "decisions_v2_expanded.csv", rows_v2)

    (out_dir / "pair_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build expanded CLIP/FAISS training-only index")
    p_idx.add_argument("--manifest", type=Path, default=Path("experiments/v2/expanded/manifest_6class.csv"))
    p_idx.add_argument("--out", type=Path, default=Path("artifacts/v2/retrieval_6class"))
    p_idx.add_argument("--batch", type=int, default=32)

    p_eval = sub.add_parser("eval-pair", help="Evaluate a trained V2 CNN pair with upgraded controller")
    p_eval.add_argument("--run-a", type=Path, required=True)
    p_eval.add_argument("--run-b", type=Path, required=True)
    p_eval.add_argument("--retrieval", type=Path, default=Path("artifacts/v2/retrieval_6class"))
    p_eval.add_argument("--out", type=Path, default=Path("artifacts/v2/pair_eval"))

    args = parser.parse_args()
    if args.cmd == "index":
        build_clip_index(args.manifest, args.out, batch_size=args.batch)
    elif args.cmd == "eval-pair":
        evaluate_pair_v2(args.run_a, args.run_b, args.retrieval, args.out)
