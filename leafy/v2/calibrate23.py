"""Class-specific validation calibration. No external or test labels enter this module."""
import json
from collections import Counter

import numpy as np

from leafy import LABELS
from leafy.cornell import write
from leafy.v2.controller23 import assess, decide
from leafy.v2.features23 import KEYS, OUT, ROOT, cohort, sha, weights
from leafy.v2.quality import calibrate_ood_thresholds, fit_temperature
from leafy.v2.research_v2 import trust_profile_generic


def prepare(rows, z, hits):
    if len(rows)!=len(z) or any(r["split"]!="validation" for r in rows):
        raise ValueError("Calibration requires validation only")
    if not np.isfinite(z).all():
        raise ValueError("Non-finite validation logits")
    y = np.array([LABELS.index(r["label"]) for r in rows])
    top = np.array([max(h["similarity"] for h in hits[r["key"]]) for r in rows])
    profile = dict(trust={},ood={},temperature={},cutoffs={})
    for i,key in enumerate(KEYS):
        model = z[:,i,:]
        pred = model.argmax(1)
        profile["temperature"][key] = fit_temperature(model,y)
        profile["trust"][key] = trust_profile_generic([
            dict(predicted_label=LABELS[p],true_label=LABELS[t]) for p,t in zip(pred,y)],LABELS)
        profile["ood"][key] = {}
        for j,label in enumerate(LABELS):
            mask = pred==j
            if mask.sum()<30:
                mask = np.ones(len(y),dtype=bool)
            params = calibrate_ood_thresholds(top[mask],model[mask],quantile=.02)
            params["n"] = int(mask.sum())
            if params["clip_sim_median"]<=params["clip_sim_threshold"]:
                raise ValueError("Degenerate CLIP calibration")
            profile["ood"][key][label] = params
    return profile


def select(cases):
    """Maximize issued answers at <=2% observed error for each predicted class."""
    cutoffs = {}
    for label in LABELS:
        group = [(c["risk"],truth!=label) for c,truth in cases
                 if c["first"]==label and c["gate"]=="score"]
        best = (0,0.)
        for step in range(1,26):
            accepted = [err for risk,err in group if risk < step/100]
            if len(accepted)>best[0] and sum(accepted)<=.02*len(accepted):
                best = (len(accepted),step/100)
        cutoffs[label] = best[1]
    return cutoffs


def fit(rows,z,hits):
    profile = prepare(rows,z,hits)
    cases = [(assess(x,hits[r["key"]],profile),r["label"]) for r,x in zip(rows,z)]
    profile["cutoffs"] = select(cases)
    return profile


def evaluate(rows,z,hits,profile):
    for r,x in zip(rows,z):
        case = assess(x,hits[r["key"]],profile)
        final,reason = decide(case,profile)
        yield dict(key=r["key"],source=r["source"],label=r["label"],primary=case["first"],
                   secondary=case["second"],risk=round(case["risk"],7),final=final,reason=reason)


def summary(rows):
    accepted = [r for r in rows if r["final"]]
    correct = sum(r["final"]==r["label"] for r in accepted)
    return dict(total=len(rows),accepted=len(accepted),correct=correct,wrong=len(accepted)-correct,
                coverage=len(accepted)/len(rows) if rows else None,
                accuracy_issued=correct/len(accepted) if accepted else None,
                reasons=dict(Counter(r["reason"] for r in rows)))


def main():
    rows = [r for r in cohort() if r["split"]=="validation"]
    hits = json.loads((ROOT/"hits.json").read_text())
    if set(hits)!={r["key"] for r in rows}:
        raise ValueError("Rebuild V2.3 neighbors after a split change")
    parents = {k:sha(weights(k)) for k in KEYS}
    z = np.array([[np.load(ROOT/k/parents[k][:16]/(r["key"]+".npy")) for k in KEYS]
                  for r in rows],dtype=float)
    folds = np.array([int(r["key"],16)%5 for r in rows])
    oof = []
    for i in range(5):
        train = [r for r,f in zip(rows,folds) if f!=i]
        held = [r for r,f in zip(rows,folds) if f==i]
        model = fit(train,z[folds!=i],hits)
        oof.extend(dict(r,fold=i) for r in evaluate(held,z[folds==i],hits,model))
    profile = fit(rows,z,hits)
    profile.update(weights=parents,index_size=len(json.loads((ROOT/"training.json").read_text())),
                   index_sha256=sha(ROOT/"train.faiss"),meta_sha256=sha(ROOT/"training.json"),
                   field_sha256=sha(OUT/"field.csv"))
    report = dict(fit=summary(list(evaluate(rows,z,hits,profile))),out_of_fold=summary(oof))
    for col in ("source","label"):
        report[col] = {k:summary([r for r in oof if r[col]==k]) for k in sorted(set(r[col] for r in oof))}
    write(OUT/"validation_oof.csv",oof)
    for name,obj in (("profile",profile),("validation",report)):
        (OUT/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(report["out_of_fold"],profile["cutoffs"])


if __name__=="__main__":
    main()
