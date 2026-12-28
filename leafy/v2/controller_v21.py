"""Opt-in four-view controller. Takes a V2 result, never labels or image paths."""
import json
import math
from collections import Counter
from pathlib import Path

from leafy import LABELS

PROFILE = Path("experiments/v21/controller.json")


def retrieval(result):
    """One vote per training blob. Discount diffuse, sparse or distant matches."""
    unique = {}
    for hit in result["neighbors"]:
        key = hit.get("blob_sha") or hit.get("path")
        s = hit["similarity"]
        if not key or hit["label"] not in LABELS or not math.isfinite(s) or not -1 <= s <= 1.00001:
            continue
        if key not in unique or s > unique[key]["similarity"]:
            unique[key] = hit
    hits = sorted(unique.values(), key=lambda h: -h["similarity"])[:5]
    top = hits[0]["similarity"] if hits else 0
    weights = {label: 0.0 for label in LABELS}
    for h in hits:
        weights[h["label"]] += math.exp((h["similarity"] - top) / 0.05)
    total = sum(weights.values()) or 1
    support = {k: v / total for k, v in weights.items()}
    winner, second = sorted(support, key=support.get, reverse=True)[:2]
    count = Counter(h["label"] for h in hits)[winner]
    floor = result["ood_thresholds"]["clip_sim_threshold"]
    median = result["ood_thresholds"]["clip_sim_median"]
    proximity = max(0., min(1., (top - floor) / (median - floor)))
    reliability = proximity * (support[winner] - support[second]) * count / 5
    return dict(support=support, winner=winner, votes=count, unique=len(hits),
                reliability=reliability, top=top)


def assess(result):
    if not result["tta"] or result["version"] != "v2":
        raise ValueError("V2.1 requires the V2 four-view pipeline")
    a, b = (result["models"][k] for k in ("convnext_tiny", "efficientnet_b3"))
    primary, alternative = a["predicted_label"], b["predicted_label"]
    e = result["evidence"]
    r = retrieval(result)
    agree = primary == alternative
    conflict = r["winner"] != primary
    strong = r["votes"] >= 4 and r["reliability"] >= .5
    # Do not treat absence of supporting neighbors as positive evidence of error.
    risk = (.4 * (1 - min(a["confidence"], b["confidence"]))
            + .25 * e["entropy_norm"] + .1 * min(1., 4 * e["js_div"])
            + .05 * (1 - min(e["trust"]))
            + .2 * r["reliability"] * conflict)
    unsafe = (r["unique"] < 3 or r["top"] < .75 or result["ood"]["severity"] == "high"
              or not math.isfinite(risk))
    revise = (not unsafe and not agree and strong and r["winner"] == alternative
              and not result["ood"]["is_ood"] and a["confidence"] < .7
              and b["confidence"] >= .95 and e["trust"][1] >= .9)
    if unsafe:
        gate = "insufficient_evidence"
    elif not agree:
        gate = "supported_revision" if revise else "model_disagreement"
    elif conflict and strong:
        gate = "strong_neighbor_conflict"
    elif result["ood"]["is_ood"] and (min(a["confidence"], b["confidence"]) < .99
                                      or (conflict and r["votes"] >= 4)):
        gate = "domain_shift"
    else:
        gate = "score"
    return dict(primary=primary, alternative=alternative, risk=risk, gate=gate, retrieval=r)


def decide(case, profile):
    gate = case["gate"]
    if gate == "score" and case["risk"] < profile["cutoff"]:
        return "retain", case["primary"]
    if gate == "supported_revision" and profile["allow_revision"]:
        return "revise", case["alternative"]
    return "defer", ""


def apply(result, profile=None):
    if profile is None:
        profile = json.loads(PROFILE.read_text(encoding="utf8"))
    case = assess(result)
    action, final = decide(case, profile)
    r = case["retrieval"]
    gate = case["gate"]
    if gate == "score":
        gate = "elevated_risk" if not final else "low_risk_agreement"
    elif gate == "supported_revision" and not final:
        gate = "revision_unvalidated"
    d = dict(result["decision"], action=action, final=final, risk=case["risk"],
             candidate=case["alternative"], rechecked=action != "retain" or result["decision"]["rechecked"],
             flag_reasons=[] if action == "retain" else [gate])
    d.pop("margin", None)
    evidence = dict(result["evidence"], support=r["support"], support_initial=r["support"][case["primary"]],
                    retrieval_reliability=r["reliability"], independent_blobs=r["unique"])
    explanation = {
        "retain": "Both models agree and the reliability-adjusted risk is below the validation cutoff.",
        "revise": "Strong, consistent neighbors support the second model over an uncertain primary prediction.",
        "defer": f"Review recommended due to {gate.replace('_', ' ')}.",
    }[action]
    return dict(result, controller="v2.1", decision=d, evidence=evidence, explanation=explanation,
                risk_threshold=profile["cutoff"], baseline_decision=result["decision"])
