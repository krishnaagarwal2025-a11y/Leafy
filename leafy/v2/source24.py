"""Source-aware calibration experiment. Freeze thresholds before replay."""
import json
from pathlib import Path
import numpy as np
from leafy.cornell import records
from leafy.v2.features23 import cohort, ROOT as OLD
from leafy.v2.ood24 import Gate, rows, scores, reject, OUT

CACHE=OLD/"clip"/"3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def embeddings(group):
    return np.stack([np.load(CACHE/(r["key"]+".npy"),allow_pickle=False) for r in group])


def fit_sources(group, values):
    if not group or any(r["split"]!="validation" for r in group):
        raise ValueError("Only known validation rows allowed")
    sources=np.array([r["source"] for r in group])
    limits={}
    for key,x in zip(("floor","margin"),values,strict=True):
        if len(x)!=len(group) or not np.isfinite(x).all():
            raise ValueError("Invalid calibration scores")
        limits[key]=min(float(np.quantile(x[sources==s],.05)) for s in set(sources))
    return limits


def main():
    gate=Gate()
    known=[r for r in cohort()+rows(OUT/"field.csv") if r["split"]=="validation"]
    values=scores(embeddings(known),*gate.banks)
    profile=dict(gate.profile,**fit_sources(known,values))
    (OUT/"source_gate.json").write_text(json.dumps(profile,indent=2)+"\n")
    held=[r for r in rows(OUT/"negative/field.csv") if r["split"]=="validation"]
    replay=[dict(r,key=r["sha256"]) for r in records(OLD/"regression.csv")]
    groups=[("calibration",known,"source"),("negative",held,"label"),("replay",replay,"cohort")]
    report={}
    for name,group,col in groups:
        stats=scores(embeddings(group),*gate.banks)
        labels=np.array([r[col] for r in group])
        for label in sorted(set(labels)):
            mask=labels==label
            report[name+"_"+label]=dict(total=int(mask.sum()),original=int(reject(stats,gate.profile)[mask].sum()),
                                         source_aware=int(reject(stats,profile)[mask].sum()))
    print(report)
    (OUT/"source_check.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
