"""Cross-fit V2.8 on validation only, then freeze before external replay."""
import json
from collections import Counter

import faiss
import numpy as np

from leafy import LABELS
from leafy.cornell import write
from leafy.v2.calibrate26 import fit as fit_base
from leafy.v2.compare25 import summarize
from leafy.v2.controller26 import probabilities
from leafy.v2.controller28 import decide, strong
from leafy.v2.evidence28 import Bank, fit_gate, apply_gate
from leafy.v2.features28 import OUT, ROOT, HASHES, validation
from leafy.v2.source24 import embeddings


def fit(rows,logits,hits):
    gate = fit_gate(rows,hits)
    evidence = [apply_gate(h,gate) for h in hits]
    profile = fit_base(rows,logits,evidence)
    profile["gate"] = gate
    profile["supported_floor"] = {}
    samples = {l:[] for l in LABELS}
    for row,z,h in zip(rows,logits,evidence,strict=True):
        p = probabilities(z,profile["temperatures"])
        a,b = [LABELS[i] for i in p.argmax(1)]
        if a==b and h["state"]=="normal" and strong(h,a):
            samples[a].append((float(p.max(1).min()),a==row["label"]))
    for label,group in samples.items():
        # Relax only on well-supported agreements with no observed validation errors.
        cutoff = profile["cutoffs"][label]
        floor = cutoff
        if label!="alternaria_leaf_spot" and cutoff<=1:
            for t in sorted({.65,.70,.75,.80,.85,.90,cutoff}):
                kept = [ok for score,ok in group if score>=t]
                if t<=cutoff and len(kept)>=20 and all(kept):
                    floor = t
                    break
        profile["supported_floor"][label] = floor
    return profile


def main():
    faiss.omp_set_num_threads(2)
    rows = validation()
    bank = Bank()
    hits = bank.query(embeddings(rows),[r["key"] for r in rows])
    logits = np.array([[np.load(ROOT/h/(r["key"]+".npy"),allow_pickle=False)
                        for h in HASHES] for r in rows],dtype=float)
    folds = np.array([int(r["key"],16)%5 for r in rows])
    held = []
    for fold in range(5):
        train = np.where(folds!=fold)[0]
        profile = fit([rows[i] for i in train],logits[train],[hits[i] for i in train])
        for i in np.where(folds==fold)[0]:
            r = rows[i]
            h = apply_gate(hits[i],profile["gate"])
            p = probabilities(logits[i],profile["temperatures"])
            d = decide(p,h,profile)
            held.append(dict(key=r["key"],truth=r["label"],source=r["source"],fold=fold,
                             ood=h["state"],without_review=decide(p,h,profile,review=False)["final"],
                             final=d["final"],reason=d["reason"]))
    profile = fit(rows,logits,hits)
    profile.update(weights=list(HASHES),banks=bank.info,validation_size=len(rows))
    (OUT/"profile.json").write_text(json.dumps(profile,indent=2,allow_nan=False)+"\n")
    write(OUT/"validation_oof.csv",held)
    report = {v:summarize(held,v) for v in ("without_review","final")}
    report["ood"] = Counter(r["ood"] for r in held)
    (OUT/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(profile["cutoffs"],report)


if __name__=="__main__":
    main()
