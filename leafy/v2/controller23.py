"""Selective policy shared between four-view calibration and the V2.3 preview."""
import math

import numpy as np

from leafy import LABELS
from leafy.v2.controller_v21 import retrieval
from leafy.v2.features23 import KEYS
from leafy.v2.quality import check_ood, softmax_np
from leafy.v2.research_v2 import detect_consensus_v2


def assess(logits, neighbors, profile):
    """No labels or filenames from the query are inputs to this decision."""
    a,b = KEYS
    if not neighbors or any(not math.isfinite(h["similarity"]) for h in neighbors):
        raise ValueError("Missing or invalid retrieval evidence")
    z = np.asarray(logits,dtype=float)
    if z.shape != (2,len(LABELS)) or not np.isfinite(z).all():
        raise ValueError("Expected two finite six-class logit vectors")
    pa,pb = [softmax_np(x[None,:],profile["temperature"][key])[0] for key,x in zip(KEYS,z)]
    first,second = LABELS[pa.argmax()],LABELS[pb.argmax()]
    trust = profile["trust"]
    det = detect_consensus_v2(pa,pb,neighbors,LABELS,trust[a],trust[b])
    th = profile["ood"][a][first]
    retr = retrieval(dict(neighbors=neighbors,ood_thresholds=th))
    top = retr["top"]
    checks = [check_ood(top,x,profile["ood"][key][label])
              for key,label,x in zip(KEYS,(first,second),z)]
    low = top < th["clip_sim_threshold"]
    # Count a similarity warning only once. The two CNN checks share the same image.
    warnings = [any(not reason.startswith("Low visual") for reason in c["reasons"]) for c in checks]
    conflict = retr["winner"] != first
    strong = conflict and retr["votes"] >= 4 and retr["reliability"] >= .5
    severe = top < .75 or retr["unique"] < 3 or (low and all(warnings))
    if severe:
        gate = "insufficient_evidence"
    elif first != second:
        gate = "model_disagreement"
    elif strong:
        gate = "strong_neighbor_conflict"
    else:
        gate = "score"
    risk = (.35*(1-min(pa.max(),pb.max())) + .18*det["entropy_norm"]
            + .07*min(1.,4*det["js_div"]) + .10*(1-det["min_trust"])
            + .15*retr["reliability"]*conflict + .08*low + .035*sum(warnings))
    ood = dict(checks[0])
    ood["reasons"] = list(dict.fromkeys(ood["reasons"]+[
        "EfficientNet: "+s for s in checks[1]["reasons"] if not s.startswith("Low visual")]))
    ood["is_ood"] = bool(ood["reasons"]) or severe
    ood["severity"] = "high" if severe else "caution" if ood["is_ood"] else "none"
    return dict(first=first,second=second,gate=gate,risk=float(risk),retrieval=retr,ood=ood,
                thresholds=th,detector=det)


def decide(case, profile):
    cutoff = profile["cutoffs"][case["first"]]
    gate = case["gate"]
    if gate=="score":
        gate = "retain" if case["risk"] < cutoff else "elevated_risk"
    return (case["first"] if gate=="retain" else ""),gate


def apply(result, profile):
    if not result["tta"]:
        raise ValueError("V2.3 requires four-view inference")
    case = assess([result["models"][k]["raw_logits"] for k in KEYS],result["neighbors"],profile)
    final,gate = decide(case,profile)
    retr = case["retrieval"]
    first = case["first"]
    d = dict(result["decision"],action="retain" if final else "defer",final=final,
             risk=case["risk"],candidate=case["second"],rechecked=not bool(final),
             flag_reasons=[] if final else [gate])
    d.pop("margin",None)
    evidence = dict(result["evidence"],support=retr["support"],support_initial=retr["support"][first],
                    retrieval_reliability=retr["reliability"],independent_blobs=retr["unique"])
    explanation = ("The models agree and risk is below the class cutoff." if final else
                   "Review recommended due to "+gate.replace("_"," ")+".")
    return dict(result,controller="v2.3",decision=d,evidence=evidence,explanation=explanation,
                risk_threshold=profile["cutoffs"][first],ood=case["ood"],ood_thresholds=case["thresholds"],
                index_size=profile["index_size"])
