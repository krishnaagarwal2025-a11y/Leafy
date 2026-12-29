"""Paired replay and ablation with the saved V2.6 controller."""
from collections import Counter
import json
import faiss
import numpy as np

from leafy import LABELS
from leafy.cornell import records,write
from leafy.v2.audit25 import audit
from leafy.v2.compare25 import summarize
from leafy.v2.controller26 import ALT, decide, probabilities
from leafy.v2.features26 import OUT
from leafy.v2.inference26 import load
from leafy.v2.source24 import embeddings
from leafy.v2.tta25 import KEYS, OUT as V25, cache_path
from leafy.v2.views24 import external


def replay(photos, old, profile, engine):
    prior = {r["sha256"]:r for r in old}
    keys = [p["key"] for p in photos]
    if len(keys)!=len(set(keys)) or set(keys)!=set(prior):
        raise ValueError("Mismatched replay")
    evidence = engine.query(embeddings(photos),keys)
    result = []
    for key,e in zip(keys,evidence,strict=True):
        row = prior[key]
        z = [np.load(cache_path(k)/(key+".npy"),allow_pickle=False) for k in KEYS]
        p = probabilities(z,profile["temperatures"])
        dec = decide(p,e,profile)
        if "ood" in row and (row["ood"]!=e["state"] or any(row[k]!=LABELS[x.argmax()] for k,x in zip(KEYS,p) if k in row)):
            raise ValueError("Baseline inputs changed")
        agreed = decide(p,e,profile,recheck=False)
        result.append(dict(file=row.get("file",""),sha256=key,cohort=row.get("cohort","audit"),
                           truth=row["truth"],v25=row["v25"],without_recheck=agreed["final"],
                           v26=dec["final"],reason=dec["reason"],ood=e["state"],
                           primary=dec["initial"],secondary=dec["secondary"],
                           primary_conf=float(p[0].max()),secondary_conf=float(p[1].max()),
                           rechecked=int(dec["rechecked"]),candidate=dec.get("candidate",""),
                           required=dec.get("required",""),gap=dec.get("evidence_gap",""),
                           neighbor_labels="|".join(n["label"] for n in e["neighbors"]),
                           alt_support=e["support"][ALT]))
    return result


def main():
    faiss.omp_set_num_threads(2)
    profile,engine = load()
    result = replay(list(external()),records(V25/"predictions.csv"),profile,engine)
    held = replay(list(audit()),records(V25/"audit.csv"),profile,engine)
    supported = [r for r in result if r["truth"] in LABELS]
    if len(result)!=437 or len(supported)!=412 or len(held)!=29:
        raise ValueError("Incomplete cohorts")
    write(OUT/"predictions.csv",result)
    write(OUT/"audit.csv",held)
    groups = {"supported":supported}
    for key in ("prior170","PlantDoc","unsupported",*LABELS):
        groups[key] = [r for r in result if key in (r["cohort"],r["truth"])]
    for key in ("complex","black_rot"):
        groups["audit_"+key] = [r for r in held if r["truth"]==key]
    report = {}
    for name,group in groups.items():
        report[name] = {k:summarize(group,k) for k in ("v25","without_recheck","v26")}
        report[name]["reasons"] = Counter(r["reason"] for r in group)
        report[name]["rechecked"] = sum(r["rechecked"] for r in group)
    report["alternaria_false_positives"] = {v:sum(r[v]==ALT and r["truth"]!=ALT for r in result)
                                             for v in ("v25","without_recheck","v26")}
    report["validation_oof"] = summarize(records(OUT/"validation_oof.csv"),"final")
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["supported"],report["alternaria_false_positives"])


if __name__=="__main__":
    main()
