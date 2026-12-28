"""Read-only regression replay after freezing profile. Uses prior V2.2 four-view logits."""
import json
from pathlib import Path
from collections import Counter

import faiss
import numpy as np

from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.features23 import OUT, ROOT, KEYS, sha, weights
from leafy.v2.index23 import vectors
from leafy.v2.controller23 import assess, decide


def external():
    rows = []
    for r in records(Path("../output/Leafy22-predictions.csv")):
        f = r["file"]
        folder = dict(p="live-check",l="field30",f="compare21",g="compare22")[f[0]]
        path = Path("artifacts")/folder/f
        if sha(path)!=r["sha256"]:
            raise ValueError(path)
        rows.append(dict(key=r["sha256"],path=path,source="external",record=r))
    if len(set(r["key"] for r in rows))!=437:
        raise ValueError("Expected all 437 external files")
    return rows


def main():
    rows = external()
    profile = json.loads((OUT/"profile.json").read_text())
    if profile["weights"]!={k:sha(weights(k)) for k in KEYS}:
        raise ValueError("Checkpoint drift")
    meta = json.loads((ROOT/"training.json").read_text())
    if sha(ROOT/"train.faiss")!=profile["index_sha256"] or sha(ROOT/"training.json")!=profile["meta_sha256"]:
        raise ValueError("Retrieval drift")
    index = faiss.read_index(str(ROOT/"train.faiss"))
    faiss.omp_set_num_threads(3)
    distances,ids = index.search(vectors(rows),5)
    results = []
    for row,sims,keys in zip(rows,distances,ids):
        r = row["record"]
        previous = json.loads((Path("artifacts/compare22")/("new"+row["path"].stem+".json")).read_text())
        if not previous["tta"] or r["v22"]!=previous["decision"]["final"]:
            raise ValueError("Prior replay mismatch")
        logits = [previous["models"][k]["raw_logits"] for k in KEYS]
        if any(LABELS[np.argmax(x)]!=r["tuned_"+k] for k,x in zip(KEYS,logits)):
            raise ValueError("Logit mismatch")
        hits = [dict(blob_sha=meta[j]["blob_sha"],label=meta[j]["label"],similarity=float(s))
                for j,s in zip(keys,sims)]
        case = assess(logits,hits,profile)
        final,reason = decide(case,profile)
        results.append(dict(file=r["file"],sha256=r["sha256"],cohort=r["cohort"] if r["truth"] in LABELS else "unsupported",
                            label=r["truth"],v22=r["v22"],v23=final,reason=reason,risk=case["risk"]))
    write(ROOT/"regression.csv",results)
    report = {}
    for group in ["prior170","PlantDoc","unsupported",*LABELS]:
        items = [r for r in results if group in (r["cohort"],r["label"])]
        report[group] = {}
        for v in ["v22","v23"]:
            n = len(items)
            issued = sum(bool(r[v]) for r in items)
            correct = sum(r[v]==r["label"] for r in items)
            report[group][v] = dict(total=n,correct=correct,wrong=issued-correct,deferred=n-issued)
        report[group]["gates"] = dict(Counter(r["reason"] for r in items))
        print(group,report[group])
    (OUT/"regression.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
