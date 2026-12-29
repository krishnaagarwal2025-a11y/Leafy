"""Measure the frozen gate alone on the earlier 437 uploads."""
import json
import numpy as np
from leafy.cornell import records
from leafy.v2.ood24 import Gate, OUT, OLD
from leafy.v2.features23 import sha


def main():
    rows=records(OLD/"regression.csv")
    cache=OLD/"clip"/"3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    if len({r["sha256"] for r in rows})!=437:
        raise ValueError("Wrong replay")
    embeddings=np.stack([np.load(cache/(r["sha256"]+".npy")) for r in rows])
    mask=Gate()(embeddings)
    report={}
    for name in sorted({r["cohort"] for r in rows}):
        group=[(r,bool(m)) for r,m in zip(rows,mask) if r["cohort"]==name]
        report[name]=dict(total=len(group),rejected=sum(m for r,m in group),
                          v23_wrong_blocked=sum(bool(r["v23"]) and r["v23"]!=r["label"] and m for r,m in group),
                          v23_correct_blocked=sum(r["v23"]==r["label"] and m for r,m in group))
    print(report)
    (OUT/"gate_replay.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
