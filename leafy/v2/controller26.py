"""Frozen selective policy for agreements and two-candidate re-evaluation."""
import math
import numpy as np

from leafy import LABELS
from leafy.v2.quality import softmax_np
from leafy.v2.tta25 import KEYS

ALT = "alternaria_leaf_spot"


def probabilities(logits, temperatures):
    z = np.asarray(logits,dtype=float)
    if z.shape!=(2,len(LABELS)) or not np.isfinite(z).all():
        raise ValueError("Expected two finite logit vectors")
    if any(not math.isfinite(temperatures[k]) or temperatures[k]<=0 for k in KEYS):
        raise ValueError("Invalid temperatures")
    return np.stack([softmax_np(x,temperatures[k]) for k,x in zip(KEYS,z)])


def decide(probs, evidence, profile, *, recheck=True):
    probs = np.asarray(probs,dtype=float)
    if (probs.shape!=(2,len(LABELS)) or not np.isfinite(probs).all() or (probs<0).any()
            or not np.allclose(probs.sum(1),1)):
        raise ValueError("Invalid class probabilities")
    candidates = [LABELS[i] for i in probs.argmax(1)]
    state = evidence["state"]
    if state not in ("normal","caution","reject"):
        raise ValueError("Unknown OOD state")
    a,b = candidates
    result = dict(initial=a,secondary=b,final="",action="defer",rechecked=False)
    if state=="reject":
        return dict(result,reason="outside_reference_distribution")
    votes,support = evidence["votes"],evidence["support"]
    if (set(support)!=set(LABELS) or set(votes)!=set(LABELS) or sum(votes.values())!=7
            or not math.isclose(sum(support.values()),1,abs_tol=1e-5)
            or any(not 0<=s<=1 for s in support.values())):
        raise ValueError("Invalid retrieval evidence")
    cut = profile["cutoffs"]
    if a==b:
        required = max(cut[a],profile["caution"] if state=="caution" else 0.)
        result["required"] = required
        if probs.max(1).min()<required:
            return dict(result,reason="low_confidence")
        if a==ALT and (votes[a]<2 or support[a]<.25):
            return dict(result,reason="unconfirmed_alternaria")
        return dict(result,action="retain",final=a,reason="agreement")
    if not recheck:
        return dict(result,reason="disagreement")
    result["rechecked"] = True
    if state!="normal":
        return dict(result,reason="uncertain_domain")
    # Compare only the two original hypotheses. Never substitute a third label.
    scores = {}
    for label in candidates:
        i = LABELS.index(label)
        reliability = [profile["trust"][k][label] for k in KEYS]
        belief = float(np.average(probs[:,i],weights=reliability))
        scores[label] = .65*belief + .35*support[label]
    winner = max(scores,key=scores.get)
    loser = b if winner==a else a
    proposer = candidates.index(winner)
    required = max(cut[winner],profile["disagreement_floor"])
    gap = scores[winner]-scores[loser]
    result.update(candidate=winner,required=required,evidence_gap=gap)
    if (votes[winner] < (5 if winner==ALT else 4) or support[winner]<.55 or gap<.20):
        return dict(result,reason="weak_evidence")
    if probs[proposer].max()<required:
        return dict(result,reason="weak_proposer")
    if probs[1-proposer].max()>=.90:
        return dict(result,reason="strong_opposition")
    return dict(result,final=winner,action="resolve",reason="evidence_supported")
