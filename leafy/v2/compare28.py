"""Matched replay and staged ablations using the same four-view V2.7 logits."""
from collections import Counter
import json

import faiss
import numpy as np

from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.audit25 import audit
from leafy.v2.compare25 import summarize
from leafy.v2.controller26 import decide as prior, probabilities
from leafy.v2.controller28 import decide
from leafy.v2.evidence28 import load
from leafy.v2.features28 import OUT
from leafy.v2.ood25 import canonical
from leafy.v2.replay27 import OUT as V27, folder
from leafy.v2.source24 import embeddings
from leafy.v2.views24 import external


def main():
    faiss.omp_set_num_threads(2)
    profile,bank = load()
    photos = list(external())
    old = {r["sha256"]:r for r in records(V27/"predictions.csv")}
    keys = [r["key"] for r in photos]
    if len(keys)!=437 or len(set(keys))!=437 or set(keys)!=set(old):
        raise ValueError("External cohort drift")
    hits = bank.query(embeddings(photos),keys)
    rows = []
    for photo,key,h in zip(photos,keys,hits,strict=True):
        r = old[key]
        z = [np.load(folder(i)/(key+".npy"),allow_pickle=False) for i in range(2)]
        p = probabilities(z,profile["temperatures"])
        d = decide(p,h,profile)
        if (r["truth"]!=photo["record"]["truth"] or d["initial"]!=r["v27_convnext_tiny"]
                or d["secondary"]!=r["v27_efficientnet_b3"]):
            raise ValueError("Changed input or raw prediction")
        rows.append(dict(file=r["file"],sha256=key,truth=r["truth"],cohort=r["cohort"],
                         v2=r["v2"],v27=r["v27"],old_review=prior(p,h,profile)["final"],
                         without_review=decide(p,h,profile,review=False)["final"],
                         v28=d["final"],reason=d["reason"],previous_ood=r["ood"],ood=h["state"],
                         peak=h["peak"],margin=h["margin"],primary=d["initial"],secondary=d["secondary"],
                         primary_conf=float(p[0].max()),secondary_conf=float(p[1].max()),
                         rechecked=int(d["rechecked"]),neighbors="|".join(n["label"] for n in h["neighbors"])))
    write(OUT/"predictions.csv",rows)
    groups = {"supported":[r for r in rows if r["truth"] in LABELS]}
    for group in ("unsupported","prior170","PlantDoc",*LABELS):
        groups[group] = [r for r in rows if group in (r["truth"],r["cohort"])]
    report = {}
    for name,group in groups.items():
        report[name] = {k:summarize(group,k) for k in ("v2","v27","old_review","without_review","v28")}
        for k in ("previous_ood","ood","reason"):
            report[name][k] = Counter(r[k] for r in group)
    held = list(audit())
    scores = bank.query(embeddings(held),[r["key"] for r in held])
    report["audit_gate"] = {label:Counter(h["state"] for r,h in zip(held,scores)
                                         if canonical(r["label"])==label)
                            for label in ("complex","black_rot")}
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["supported"],report["unsupported"],report["audit_gate"])


if __name__=="__main__":
    main()
