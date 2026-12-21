"""Reconsider uncertain six-class predictions using two additional views."""

import csv
import json
from pathlib import Path

import numpy as np

from leafy import LABELS
from leafy.consensus import MODELS, detect, load_queries, summarize
from leafy.trust import trust_profile

OUTPUT = Path("artifacts/reevaluation")


def evidence(query, predictions, profiles, models=MODELS):
    hits = query["neighbors"]
    if len(hits) != 5 or any(hit["label"] not in LABELS for hit in hits):
        raise ValueError("Expected five labeled training neighbors")
    scores = np.array([hit["similarity"] for hit in hits])
    if not np.isfinite(scores).all():
        raise ValueError("Invalid neighbor similarity")
    weights = np.exp((scores - scores.max()) / 0.05)
    support = {label: 0.0 for label in LABELS}
    for hit, weight in zip(hits, weights / weights.sum()):
        support[hit["label"]] += float(weight)
    rows = [predictions[m][query["path"]] for m in models]
    labels = [row["predicted_label"] for row in rows]
    confidence = [float(row["confidence"]) for row in rows]
    if not all(0 <= value <= 1 for value in confidence):
        raise ValueError("Invalid model confidence")
    trust = [profiles[m][label]["trust"] for m, label in zip(models, labels)]
    original = labels[0]
    original_status = detect(*labels, hits)[0]
    # Broaden the candidate pool before the more expensive second look.
    revisit = (labels[0] != labels[1] or min(confidence) < 0.8
               or support[original] < 0.65 or original_status == "review")
    return {
        "path": query["path"], "split": query["split"],
        **dict(zip(models, labels)), "original_status": original_status,
        "confidence": confidence, "trust": trust, "support": support, "revisit": revisit,
    }


def second_pass(cases):
    import torch
    from joblib import load
    from PIL import Image, ImageOps
    from torchvision.transforms.functional import normalize, to_tensor

    from leafy.baseline import make_encoder

    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    default_hub = torch.hub.get_dir()
    local_hub = Path("artifacts/torch/hub")
    for model in MODELS:
        local = model == "resnet18" and (local_hub / "checkpoints/resnet18-f37072fd.pth").exists()
        try:
            torch.hub.set_dir(str(local_hub) if local else default_hub)
            encoder, transform = make_encoder(model)
        finally:
            torch.hub.set_dir(default_hub)
        encoder.to(device)
        classifier = load(Path("artifacts/baselines") / model / "six_class/classifier.joblib")
        if set(classifier.classes_) != set(LABELS):
            raise ValueError(f"Stale classifier for {model}")
        size = transform.crop_size[0]
        for start in range(0, len(cases), 4):
            batch = cases[start:start + 4]
            views = []
            for case in batch:
                with Image.open(Path("data/raw/appleleaf9") / case["path"]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    full = ImageOps.pad(image, (size, size), color=(124, 116, 104))
                    tensor = normalize(to_tensor(full), transform.mean, transform.std)
                    views.extend([tensor, tensor.flip(-1)])
            with torch.inference_mode():
                features = encoder(torch.stack(views).to(device)).cpu().numpy()
            probabilities = classifier.predict_proba(features).reshape(len(batch), 2, -1)
            for case, pair in zip(batch, probabilities):
                case[model + "_views"] = [
                    dict(zip(classifier.classes_, map(float, values))) for values in pair
                ]


def assess(case, profiles, primary, models=MODELS, *, retrieval_weight=0.2):
    original = case[primary]
    case["initial"] = original
    if not case["revisit"]:
        case.update(risk=0.0, candidate=original, revise=False, reason="stable first pass")
        return

    votes = []
    combined = {}
    for label in LABELS:
        score = 0.0
        for model in models:
            views = case[model + "_views"]
            probability = sum(view[label] for view in views) / len(views)
            score += probability * profiles[model][label]["trust"] / len(models)
        combined[label] = (1 - retrieval_weight) * score + retrieval_weight * case["support"][label]
    for model in models:
        votes.extend(max(view, key=view.get) for view in case[model + "_views"])
    candidate = max(combined, key=combined.get)
    margin = combined[candidate] - combined[original]
    # The two views of one encoder are correlated. Require independent
    # retrieval support before replacing the original diagnosis.
    corroborated = votes.count(candidate) >= 2 and case["support"][candidate] >= 0.6
    revise = candidate != original and corroborated and margin >= 0.15
    first_support = sum(
        confidence * trust for model, confidence, trust in zip(models, case["confidence"], case["trust"])
        if case[model] == original
    ) / len(models)
    risk = 1 - (0.7 * combined[original] + 0.3 * first_support)
    # A change of framing alone can destabilize both encoders.
    if case["support"][original] >= 0.5:
        risk *= 0.5
    case.update(risk=risk, candidate=candidate, revise=revise,
                reason="corroborated alternative" if revise else "insufficient evidence to switch")


def decide(case, threshold, models=MODELS, *, gate=True):
    agreement = case["original_status"] != "disagreement"
    conflict = case["original_status"] == "review"
    weak_trust = min(case["trust"]) < 0.75
    flagged = conflict and (not gate or weak_trust or case["risk"] >= threshold)
    status = "disagreement"
    if agreement:
        status = "review" if flagged else "unflagged_agreement"
    action = "retain"
    final = case["initial"]
    if case["revise"] and (flagged or not agreement):
        action, final = "revise", case["candidate"]
    elif flagged or (not agreement and case["risk"] >= threshold):
        action, final = "defer", ""
    return {
        "path": case["path"], "split": case["split"],
        **{model: case[model] for model in models},
        "original_status": case["original_status"], "status": status,
        "rechecked": case["revisit"], "risk": case["risk"], "weak_trust": weak_trust,
        "initial": case["initial"], "candidate": case["candidate"],
        "action": action, "final": final,
    }


def report(rows, models=MODELS):
    from sklearn.metrics import f1_score

    accepted = [r for r in rows if r["action"] != "defer"]
    revised = [r for r in rows if r["action"] == "revise"]
    original = [dict(r, status=r["original_status"]) for r in rows]
    # Compare risk rankings at exactly the original flag count for this split.
    budget = sum(r["status"] == "review" for r in original)
    agreements = [r for r in rows if r["status"] != "disagreement"]
    ranked = sorted(agreements, key=lambda r: (r["status"] != "review", -r["risk"]))
    matched = [dict(r, status="review" if i < budget else "unflagged_agreement")
               for i, r in enumerate(ranked)]
    matched.extend(r for r in rows if r["status"] == "disagreement")
    return {
        "original_detector": summarize(original, models),
        "new_detector": summarize(rows, models),
        "new_detector_at_original_flag_count": summarize(matched, models),
        "rechecked": sum(r["rechecked"] for r in rows),
        "retained": len(accepted) - len(revised),
        "revised": len(revised),
        "deferred": len(rows) - len(accepted),
        "errors_fixed": sum(r["final"] == r["true_label"] for r in revised),
        "correct_answers_lost": sum(r["initial"] == r["true_label"] for r in revised),
        "initial_errors_all": sum(r["initial"] != r["true_label"] for r in rows),
        "initial_errors_on_accepted": sum(r["initial"] != r["true_label"] for r in accepted),
        "final_errors_on_accepted": sum(r["final"] != r["true_label"] for r in accepted),
        "coverage": len(accepted) / len(rows),
        "initial_accuracy_on_accepted": (sum(r["initial"] == r["true_label"] for r in accepted)
                                         / len(accepted)) if accepted else None,
        "final_accuracy_on_accepted": (sum(r["final"] == r["true_label"] for r in accepted)
                                       / len(accepted)) if accepted else None,
        "accepted_macro_f1": f1_score(
            [r["true_label"] for r in accepted], [r["final"] for r in accepted],
            labels=LABELS, average="macro", zero_division=0,
        ) if accepted else None,
    }


def risk_cutoff(cases):
    risks = [c["risk"] for c in cases
             if c["split"] == "validation" and c["original_status"] != "disagreement"]
    return max(0.5, float(np.quantile(risks, 0.9))) if risks else 0.5


def evaluate(queries, predictions, models, recheck, output):
    profiles = {m: trust_profile(predictions[m].values()) for m in models}
    cases = [evidence(q, predictions, profiles, models) for q in queries]
    selected = [case for case in cases if case["revisit"]]
    print(f"Rechecking {len(selected)} of {len(cases)} images", flush=True)
    if selected and recheck(selected) is False:
        # A bounded hosted batch may have only one agent's second opinion.
        return None
    output.mkdir(parents=True, exist_ok=True)
    (output / "trust.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    primary = max(models, key=lambda m: sum(p["correct"] for p in profiles[m].values()))
    for case in cases:
        assess(case, profiles, primary, models)
    # Set the risk cutoff on validation agreements only, targeting 10% flags.
    threshold = risk_cutoff(cases)
    decisions = [decide(case, threshold, models) for case in cases]
    for row, query in zip(decisions, queries):
        row["true_label"] = query["true_label"]
    metrics = {"primary": primary, "risk_threshold": threshold}
    for split in ("validation", "test"):
        metrics[split] = report([r for r in decisions if r["split"] == split], models)
    (output / "evidence.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    with (output / "decisions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    evaluate(*load_queries(details=True), MODELS, second_pass, OUTPUT)
