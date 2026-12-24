"""Evaluate trained Leafy V2 CNN models & selective controller on untouched Cornell Plant Pathology 2020.

Uses the exact same screened 1,559 eligible Cornell images (`results/cornell/audit.csv`,
`healthy`: 405, `rust`: 576, `scab`: 578) from the pinned Hugging Face mirror.
All 6 (or 9) output classes remain possible; predictions outside the 3 shared labels count as errors.
Never touches training or thresholds.
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from leafy.cornell import DATA, DIGEST, OUT, REV, SHARED, SOURCE, download, images, records, write
from leafy.v2.quality import ece_score, softmax_np
from leafy.v2.segment import FILL, view
from leafy.v2.train import build_backbone


def load_eligible_cornell(audit_csv: Path = OUT / "audit.csv") -> list[tuple[str, str, bytes]]:
    """Load the exact 1,559 eligible Cornell images matching the frozen V1 audit."""
    audit_rows = records(audit_csv)
    eligible_ids = {r["image_id"]: r["label"] for r in audit_rows if r["status"] == "eligible"}
    out = []
    for i, (label, content) in enumerate(images()):
        img_id = f"cornell_{i:04d}"
        if img_id in eligible_ids:
            assert label == eligible_ids[img_id], f"Cornell label mismatch at {img_id}"
            out.append((img_id, label, content))
    assert len(out) == len(eligible_ids), f"Expected {len(eligible_ids)}, got {len(out)}"
    print(f"Loaded {len(out)} eligible Cornell images: {Counter(l for _, l, _ in out)}", flush=True)
    return out


def eval_models_on_cornell(
    run_dirs: list[Path],
    out_dir: Path,
    *,
    retrieval_dir: Path | None = None,
    use_tta: bool = True,
    batch_size: int = 32,
):
    import torch
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from torch import nn
    from torchvision import transforms as T

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = load_eligible_cornell()
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    all_model_probs: dict[str, np.ndarray] = {}
    all_model_labels: dict[str, list[str]] = {}
    summary: dict[str, dict] = {}
    y_true = [l for _, l, _ in items]

    for run_dir in run_dirs:
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.exists():
            print(f"Skipping missing checkpoint: {ckpt_path}", flush=True)
            continue
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        cfg = ck["config"]
        labels = list(cfg["labels"])
        size = int(cfg.get("size", 224))
        mode = cfg.get("mode", "original")
        remove_bg = mode in ("masked", "masked_legacy")
        seg_mode = "legacy" if mode == "masked_legacy" else "adaptive"
        temp = float(ck.get("temperature", 1.0))

        net, _, _, _ = build_backbone(cfg["model"], len(labels), pretrained=False)
        net.load_state_dict(ck["model"])
        net.eval().to(device)

        print(f"Evaluating {run_dir.name} ({mode}, size={size}, T={temp:.3f}, tta={use_tta}) on {len(items)} Cornell images...", flush=True)
        logits_chunks = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            tensors = []
            for _, _, content in batch:
                with Image.open(io.BytesIO(content)) as src:
                    im = ImageOps.exif_transpose(src).convert("RGB")
                    prep = view(im, size, remove=remove_bg, mode=seg_mode)[0]
                arr = np.asarray(prep, dtype=np.uint8)
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
            full = torch.stack(tensors).to(device, non_blocking=True).float().div_(255.0)
            with torch.inference_mode():
                if use_tta:
                    b, c, h, w = full.shape
                    dy, dx = max(1, int(round(h * 0.06))), max(1, int(round(w * 0.06)))
                    zoom = nn.functional.interpolate(
                        full[:, :, dy : h - dy, dx : w - dx], size=(h, w), mode="bilinear", align_corners=False
                    )
                    vs = torch.stack([full, full.flip(-1), zoom, zoom.flip(-1)], dim=1).reshape(b * 4, c, h, w)
                    vs = (vs - norm_mean) / norm_std
                    lg = net(vs).float().view(b, 4, -1).mean(dim=1)
                else:
                    lg = net((full - norm_mean) / norm_std).float()
            logits_chunks.append(lg.cpu().numpy())

        logits_all = np.concatenate(logits_chunks, axis=0)
        probs_all = softmax_np(logits_all, temperature=temp)
        preds = [labels[int(p.argmax())] for p in probs_all]
        all_model_probs[run_dir.name] = probs_all
        all_model_labels[run_dir.name] = labels

        # Per-class metrics (especially scab, healthy, rust) + false healthy calls!
        acc = accuracy_score(y_true, preds)
        mf1 = f1_score(y_true, preds, labels=list(SHARED), average="macro", zero_division=0)
        rep = classification_report(y_true, preds, labels=list(SHARED), zero_division=0, output_dict=True)
        scab_idx = [i for i, l in enumerate(y_true) if l == "scab"]
        scab_acc = sum(preds[i] == "scab" for i in scab_idx) / max(1, len(scab_idx))
        false_healthy = sum(p == "healthy" and t != "healthy" for t, p in zip(y_true, preds))
        outside = sum(p not in SHARED for p in preds)

        summary[run_dir.name] = {
            "total": len(items),
            "accuracy": round(acc, 5),
            "macro_f1_shared3": round(mf1, 5),
            "scab_recall": round(scab_acc, 5),
            "scab_f1": round(rep["scab"]["f1-score"], 5),
            "rust_recall": round(rep["rust"]["recall"], 5),
            "healthy_recall": round(rep["healthy"]["recall"], 5),
            "false_healthy_count": int(false_healthy),
            "outside_shared3": int(outside),
            "temperature": round(temp, 4),
            "confusion_labels": labels,
            "confusion_matrix": confusion_matrix(y_true, preds, labels=labels).tolist(),
        }
        print(
            f"  -> {run_dir.name}: acc={acc:.4f} f1={mf1:.4f} | scab_rec={scab_acc:.4f} "
            f"rust_rec={rep['rust']['recall']:.4f} healthy_rec={rep['healthy']['recall']:.4f} "
            f"false_healthy={false_healthy} outside3={outside}",
            flush=True,
        )
        np.savez_compressed(out_dir / f"cornell_{run_dir.name}.npz", logits=logits_all, probs=probs_all, labels=np.array(labels))
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Optional CLIP/FAISS + upgraded selective pair evaluation on Cornell if retrieval_dir exists!
    if retrieval_dir is not None and (retrieval_dir / "clip_train.npy").exists() and len(all_model_probs) >= 2:
        import faiss
        from leafy.retrieval import encode, search
        from leafy.v2.research_v2 import detect_consensus_v2, trust_profile_generic

        # Use top 2 6-class models (same label space).
        names6 = [n for n, ls in all_model_labels.items() if len(ls) == 6]
        if len(names6) >= 2:
            na, nb = names6[-1], names6[-2]
            labels6 = tuple(all_model_labels[na])
            print(f"Running V2 selective pair evaluation on Cornell: {na} + {nb}...", flush=True)
            # Save temp JPEGs for CLIP encode if not cached.
            tmp_dir = DATA / "eligible_cache"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            paths = []
            for img_id, _, content in items:
                fp = tmp_dir / f"{img_id}.jpg"
                if not fp.exists():
                    fp.write_bytes(content)
                paths.append(fp)
            tr_meta = json.loads((retrieval_dir / "training.json").read_text(encoding="utf-8"))
            tr_vecs = np.load(retrieval_dir / "clip_train.npy", allow_pickle=False)
            index = faiss.IndexFlatIP(tr_vecs.shape[1])
            index.add(tr_vecs)
            q_vecs = encode(paths, batch_size=64)
            hits = search(index, tr_meta, q_vecs, 5)

            # Use validation-only trust from run_dir/validation.csv!
            def _load_trust(name: str):
                rd = next(d for d in run_dirs if d.name == name)
                val_rows = records(rd / "validation.csv")
                return trust_profile_generic(val_rows, labels6)

            ta, tb = _load_trust(na), _load_trust(nb)
            # Calibrate threshold from pair_eval/pair_metrics.json if present, else conservative 0.48.
            th = 0.48
            pm_file = run_dirs[0].parent / "pair_eval/pair_metrics.json"
            if pm_file.exists():
                th = float(json.loads(pm_file.read_text()).get("risk_threshold_val", 0.48))

            pa_all, pb_all = all_model_probs[na], all_model_probs[nb]
            rows_out = []
            for i, (img_id, true_l, _) in enumerate(items):
                det = detect_consensus_v2(pa_all[i], pb_all[i], hits[i], labels6, ta, tb)
                comb = {}
                for j, l in enumerate(labels6):
                    ms = 0.5 * (pa_all[i, j] * ta[l]["trust"] + pb_all[i, j] * tb[l]["trust"])
                    comb[l] = 0.8 * ms + 0.2 * det["support"][l]
                cand = max(comb, key=comb.get)
                init = labels6[int(pa_all[i].argmax())]
                margin = comb[cand] - comb[init]
                flagged = det["agreement"] and (det["original_status"] == "review" or det["risk_score"] >= th)
                revise = (cand != init) and (det["support"][cand] >= 0.60) and (margin >= 0.12) and (flagged or not det["agreement"])
                if revise:
                    action, final = "revise", cand
                elif flagged or (not det["agreement"] and det["risk_score"] >= th):
                    action, final = "defer", ""
                else:
                    action, final = "retain", init
                rows_out.append(
                    {
                        "image_id": img_id,
                        "true_label": true_l,
                        "pred_a": init,
                        "pred_b": labels6[int(pb_all[i].argmax())],
                        "agreement": det["agreement"],
                        "orig_status": det["original_status"],
                        "flagged_v2": flagged,
                        "risk_score": round(det["risk_score"], 5),
                        "action": action,
                        "final": final,
                    }
                )
            write(out_dir / "cornell_decisions_v2.csv", rows_out)
            acc_rows = [r for r in rows_out if r["action"] != "defer"]
            rev_rows = [r for r in rows_out if r["action"] == "revise"]
            scab_acc_rows = [r for r in acc_rows if r["true_label"] == "scab"]
            agree = [r for r in rows_out if r["agreement"]]
            errs = [r for r in agree if r["pred_a"] != r["true_label"]]
            orig_f = [r for r in agree if r["orig_status"] == "review"]
            v2_f = [r for r in agree if r["flagged_v2"]]
            summary["selective_pair_v2"] = {
                "pair": [na, nb],
                "threshold": th,
                "total": len(rows_out),
                "accepted": len(acc_rows),
                "coverage": round(len(acc_rows) / len(rows_out), 5),
                "initial_acc_on_accepted": round(sum(r["pred_a"] == r["true_label"] for r in acc_rows) / max(1, len(acc_rows)), 5),
                "final_acc_on_accepted": round(sum(r["final"] == r["true_label"] for r in acc_rows) / max(1, len(acc_rows)), 5),
                "external_scab_accepted_acc": round(sum(r["final"] == "scab" for r in scab_acc_rows) / max(1, len(scab_acc_rows)), 5),
                "external_scab_accepted_n": len(scab_acc_rows),
                "revised": len(rev_rows),
                "errors_fixed": sum(r["final"] == r["true_label"] for r in rev_rows),
                "correct_lost": sum(r["pred_a"] == r["true_label"] for r in rev_rows),
                "agreements": len(agree),
                "shared_errors": len(errs),
                "orig_shared_error_recall": round(sum(r["pred_a"] != r["true_label"] for r in orig_f) / max(1, len(errs)), 5),
                "v2_shared_error_recall": round(sum(r["pred_a"] != r["true_label"] for r in v2_f) / max(1, len(errs)), 5),
                "v2_flag_precision": round(sum(r["pred_a"] != r["true_label"] for r in v2_f) / max(1, len(v2_f)), 5),
            }
            print("Cornell selective pair V2:", json.dumps(summary["selective_pair_v2"], indent=2), flush=True)

    (out_dir / "cornell_v2_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/v2/cornell_v2"))
    parser.add_argument("--retrieval", type=Path, default=None)
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()
    eval_models_on_cornell(args.runs, args.out, retrieval_dir=args.retrieval, use_tta=not args.no_tta)
