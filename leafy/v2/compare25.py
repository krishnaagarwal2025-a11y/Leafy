"""Compare the frozen two-by-two gate and TTA variants, without tuning on replay."""
from collections import Counter
import json

import faiss
import numpy as np
from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.audit25 import audit
from leafy.v2.inference25 import predict, decide
from leafy.v2.ood25 import canonical, load_gate, scores
from leafy.v2.source24 import embeddings
from leafy.v2.tta25 import KEYS, OUT, PARENT, cache_path
from leafy.v2.views24 import external


def models_for(photo, info):
    return {k:predict(np.load(cache_path(k)/(photo["key"]+".npy"),allow_pickle=False),
                      info[k]["temperature"]) for k in KEYS}


def old_gate(models, blocked):
    a,b = [models[k] for k in KEYS]
    if blocked or a["label"]!=b["label"] or min(a["confidence"],b["confidence"])<.9:
        return ""
    return a["label"]


def summarize(group, key):
    issued = sum(bool(r[key]) for r in group)
    correct = sum(r[key]==r["truth"] for r in group)
    return dict(total=len(group),correct=correct,wrong=issued-correct,deferred=len(group)-issued,
                coverage=issued/len(group),accuracy_issued=correct/issued if issued else None)


def main():
    faiss.omp_set_num_threads(2)
    profile,banks = load_gate()
    info = json.loads((PARENT/"gpu_results.json").read_text())
    photos = list(external())
    old = {r["sha256"]:r for r in records(PARENT/"replay_predictions.csv")}
    if len(photos)!=437 or {p["key"] for p in photos}!=set(old) or len(old)!=437:
        raise ValueError("Incomplete replay")
    if set(old).intersection(r["sha256"] for r in records(OUT/"references.csv")):
        raise ValueError("Reference overlap")
    result = []
    for photo,peak,margin in zip(photos,*scores(embeddings(photos),*banks),strict=True):
        prior = old[photo["key"]]
        if prior["truth"]!=photo["record"]["truth"]:
            raise ValueError("Changed truth")
        single = {k:dict(label=prior[k],confidence=float(prior[k+"_confidence"])) for k in KEYS}
        tta = models_for(photo,info)
        blocked = bool(int(prior["blocked"]))
        if old_gate(single,blocked)!=prior["v24"]:
            raise ValueError("Baseline did not reproduce")
        final = decide(tta,peak,margin,profile)
        row = {k:prior[k] for k in ("file","sha256","cohort","truth","v2","v21","v22","v23","v24")}
        row.update(old_gate_tta=old_gate(tta,blocked),new_gate_single=decide(single,peak,margin,profile)["final"],
                   v25=final["final"],reason=final["reason"],ood=final["ood"],peak=float(peak),margin=float(margin))
        for k in KEYS:
            row[k]=tta[k]["label"]
            row[k+"_confidence"]=tta[k]["confidence"]
        result.append(row)
    write(OUT/"predictions.csv",result)
    held = list(audit())
    check = []
    for photo,peak,margin in zip(held,*scores(embeddings(held),*banks),strict=True):
        final = decide(models_for(photo,info),peak,margin,profile)
        check.append(dict(sha256=photo["key"],truth=canonical(photo["label"]),v25=final["final"],
                          reason=final["reason"],ood=final["ood"]))
    write(OUT/"audit.csv",check)
    supported = [r for r in result if r["truth"] in LABELS]
    if len(supported)!=412:
        raise ValueError("Unexpected number of supported cases")
    report = {}
    variants = ("v2","v21","v22","v23","v24","old_gate_tta","new_gate_single","v25",*KEYS)
    for label in ("supported","prior170","PlantDoc","unsupported",*LABELS):
        group = supported if label=="supported" else [r for r in result if label in (r["truth"],r["cohort"])]
        report[label] = {v:summarize(group,v) for v in variants}
        report[label]["reasons"] = Counter(r["reason"] for r in group)
        print(label,report[label]["v25"])
    report["audit"] = {label:summarize([r for r in check if r["truth"]==label],"v25")
                       for label in ("black_rot","complex")}
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
