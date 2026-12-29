"""Selective review with agreement recovery and class-specific evidence safeguards."""
import numpy as np

from leafy import LABELS
from leafy.v2.controller26 import ALT, decide as baseline
from leafy.v2.tta25 import KEYS


def strong(hit,label):
    return hit["votes"][label]>=5 and hit["support"][label]>=.70


def decide(probs,hit,profile,*,review=True):
    # Reuse input validation, OOD rejection and the agreement confidence policy.
    result = baseline(probs,hit,profile,recheck=False)
    if hit["state"]=="reject":
        return result
    a,b = result["initial"],result["secondary"]
    votes,support = hit["votes"],hit["support"]
    probs = np.asarray(probs)
    if a==b:
        if not review:
            return result
        rival = max(support,key=support.get)
        if rival!=a and strong(hit,rival) and votes[a]==0:
            return dict(result,action="defer",final="",reason="contradictory_neighbors",rechecked=True)
        if (result["reason"]=="low_confidence" and strong(hit,a)
                and profile["cutoffs"][a]<=1 and a!=ALT):
            floor = profile["supported_floor"][a]
            if hit["state"]=="caution":
                floor = max(floor,profile["cutoffs"][a],.90)
            if probs.max(1).min()>=floor:
                return dict(result,action="retain",final=a,reason="supported_agreement",
                            required=floor,rechecked=True)
        return result
    if not review:
        return result
    result["rechecked"] = True
    if hit["state"]!="normal":
        return dict(result,reason="uncertain_domain")
    # A third class may veto the two CNN proposals but can never be issued.
    scores = {}
    for j,label in enumerate(LABELS):
        trust = [profile["trust"][key][label] for key in KEYS]
        scores[label] = .65*float(np.average(probs[:,j],weights=trust))+.35*support[label]
    winner,runner = sorted(scores,key=scores.get,reverse=True)[:2]
    gap = scores[winner]-scores[runner]
    result.update(candidate=winner,evidence_gap=gap)
    if winner not in (a,b):
        return dict(result,reason="third_class_conflict")
    i = (a,b).index(winner)
    floor = max(profile["cutoffs"][winner],profile["disagreement_floor"])
    result["required"] = floor
    if (votes[winner]<4 or support[winner]<.55 or gap<.20
            or (winner in (ALT,"rust") and not strong(hit,winner))):
        return dict(result,reason="weak_evidence")
    if probs[i].max()<floor:
        return dict(result,reason="weak_proposer")
    if probs[1-i].max()>=.90:
        return dict(result,reason="strong_opposition")
    return dict(result,action="resolve",final=winner,reason="evidence_supported")
