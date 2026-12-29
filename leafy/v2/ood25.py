"""V2.5 reference separation and field-aware calibration. No external replay inputs."""
import json
from collections import Counter

import faiss
import numpy as np

from leafy import LABELS, SOURCE_LABELS
from leafy.cornell import write
from leafy.v2.features23 import cohort
from leafy.v2.index23 import vectors
from leafy.v2.ood24 import rows, scores, ROOT as PREVIOUS
from leafy.v2.tta25 import ROOT, OUT, PARENT, KEYS, digest


def canonical(label):
    if label in ("frog_eye_leaf_spot", "Frogeye leaf spot"):
        return SOURCE_LABELS["Frogeye leaf spot"]
    if label not in (*LABELS, "complex"):
        raise ValueError(f"Unmapped label {label}")
    return label


def route(row):
    label = canonical(row["label"])
    if row["split"] not in ("train", "validation"):
        raise ValueError("Unexpected split")
    if row["split"] == "validation":
        return "audit"
    return "negative" if label == "complex" else "known"


def calibrate(validation, values):
    if not validation or any(r["split"] != "validation" or r["label"] not in LABELS for r in validation):
        raise ValueError("Only supported validation examples can set thresholds")
    field = np.array([r["source"] != "v2" for r in validation])
    if not field.any() or field.all():
        raise ValueError("Both original and field data required")
    peak, margin = values
    if any(x.shape != field.shape or not np.isfinite(x).all() for x in values):
        raise ValueError("Bad validation scores")

    # Assign equal influence to field and original images regardless of sample count.
    def balanced(x, q):
        return float(np.mean([np.quantile(x[mask], q) for mask in (field, ~field)]))

    return dict(floor=balanced(peak, .05), margin=balanced(margin, .05),
                severe_floor=float(min(np.quantile(peak[m], .01) for m in (field, ~field))),
                confidence=.90, caution_confidence=.98)


def level(peak, margin, profile):
    if not np.isfinite([peak, margin]).all() or not -1.001 <= peak <= 1.001 or abs(margin)>2.001:
        raise ValueError("Invalid retrieval scores")
    low = peak < profile["floor"]
    weak = margin < profile["margin"]
    if peak < profile["severe_floor"] or margin < 0 or (low and weak):
        return "reject"
    return "caution" if low or weak else "normal"


def load_gate():
    profile = json.loads((OUT/"gate.json").read_text())
    info = json.loads((PARENT/"gpu_results.json").read_text())
    if profile["weights"] != {k:info[k]["sha256"] for k in KEYS}:
        raise ValueError("Changed checkpoints")
    banks = []
    for name in ("known", "negative"):
        path = ROOT/(name+".faiss")
        if digest(path) != profile[name]["sha256"]:
            raise ValueError("Reference mismatch")
        banks.append(faiss.read_index(str(path)))
    return profile, banks


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    faiss.omp_set_num_threads(2)
    parent = json.loads((PARENT/"gate.json").read_text())
    path = PREVIOUS/"known.faiss"
    if digest(path) != parent["known"]["sha256"]:
        raise ValueError("Wrong V2.4 index")
    known = faiss.read_index(str(path))
    negative = faiss.IndexFlatIP(known.d)
    extra = rows(PARENT/"negative/field.csv")
    base = rows(PARENT/"field.csv") + cohort()
    keys = [r["key"] for r in base + extra]
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated reference or validation key")
    mapping = [dict(sha256=r["key"], original=r["label"], label=canonical(r["label"]),
                    split=r["split"], role=route(r)) for r in extra]
    for role, bank in (("known",known), ("negative",negative)):
        group = [r for r in extra if route(r)==role]
        bank.add(vectors(group))
    write(OUT/"references.csv",mapping)
    val = [r for r in base if r["split"]=="validation"]
    values = scores(vectors(val), known, negative)
    profile = calibrate(val, values)
    profile["weights"] = {k:v["sha256"] for k,v in json.loads((PARENT/"gpu_results.json").read_text()).items()}
    for name,bank in (("known",known),("negative",negative)):
        path = ROOT/(name+".faiss")
        faiss.write_index(bank,str(path))
        profile[name] = dict(size=bank.ntotal,sha256=digest(path))
    (OUT/"gate.json").write_text(json.dumps(profile,indent=2)+"\n")
    audit = [r for r in extra if route(r)=="audit"]
    held = scores(vectors(audit),known,negative)
    report = {}
    for group, data in ((val,values),(audit,held)):
        for r,p,m in zip(group,*data):
            key = r["source"] if group is val else "audit_"+canonical(r["label"])
            report.setdefault(key,Counter())[level(p,m,profile)] += 1
    (OUT/"gate_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(profile,report)


if __name__=="__main__":
    main()
