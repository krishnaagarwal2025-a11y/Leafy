"""Fit four-view temperatures, predicted-class precision and acceptance thresholds."""
import json
from collections import Counter
import faiss
import numpy as np

from leafy import LABELS
from leafy.cornell import write
from leafy.v2.controller26 import ALT, probabilities, decide
from leafy.v2.features26 import OUT, validation, folder
from leafy.v2.evidence26 import Evidence, metadata_hash
from leafy.v2.quality import fit_temperature
from leafy.v2.source24 import embeddings
from leafy.v2.tta25 import KEYS


def cutoff(label, agreements):
    # A low-tail guard on correct agreements plus an observed precision constraint.
    correct = [p for p,ok in agreements if ok]
    if len(correct)<20:
        return 1.01
    start = .97 if label==ALT else float(np.clip(np.quantile(correct,.05),.75,.90))
    for t in sorted({start,.995,.999,*[i/100 for i in range(75,100)]}):
        if t<start:
            continue
        accepted = [ok for p,ok in agreements if p>=t]
        budget = 0 if label==ALT else .02*len(accepted)
        if len(accepted)>=20 and accepted.count(False)<=budget:
            return float(t)
    return 1.01  # fail closed when evidence is insufficient


def fit(rows, logits, evidence):
    if (not rows or len(rows)!=len(evidence) or any(r["split"]!="validation" for r in rows)
            or logits.shape!=(len(rows),2,len(LABELS)) or not np.isfinite(logits).all()):
        raise ValueError("Expected validation-only calibration inputs")
    y = np.array([LABELS.index(r["label"]) for r in rows])
    temp = {k:float(fit_temperature(logits[:,i,:],y)) for i,k in enumerate(KEYS)}
    probs = np.stack([probabilities(z,temp) for z in logits])
    pred = probs.argmax(2)
    trust = {}
    for i,k in enumerate(KEYS):
        trust[k] = {}
        for j,l in enumerate(LABELS):
            mask = pred[:,i]==j
            trust[k][l] = float(((y[mask]==j).sum()+1)/(mask.sum()+2))
    cutoffs = {}
    for j,l in enumerate(LABELS):
        agreements = [(float(p.max(1).min()),bool(i==j)) for p,i,(a,b),e in zip(probs,y,pred,evidence)
                      if a==b==j and e["state"]!="reject"]
        cutoffs[l] = cutoff(l,agreements)
    return dict(temperatures=temp,trust=trust,cutoffs=cutoffs,caution=.98,disagreement_floor=.85)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    faiss.omp_set_num_threads(2)
    rows = validation()
    engine = Evidence()
    hits = engine.query(embeddings(rows),[r["key"] for r in rows])
    logits = np.array([[np.load(folder(k)/(r["key"]+".npy"),allow_pickle=False)
                        for k in KEYS] for r in rows],dtype=float)
    folds = np.array([int(r["key"],16)%5 for r in rows])
    held = []
    for fold in range(5):
        train = np.where(folds!=fold)[0]
        profile = fit([rows[i] for i in train],logits[train],[hits[i] for i in train])
        for i in np.where(folds==fold)[0]:
            decision = decide(probabilities(logits[i],profile["temperatures"]),hits[i],profile)
            held.append(dict(key=rows[i]["key"],truth=rows[i]["label"],source=rows[i]["source"],
                             fold=fold,final=decision["final"],reason=decision["reason"]))
    profile = fit(rows,logits,hits)
    profile.update(gate_sha256=metadata_hash(engine.gate),metadata_sha256=metadata_hash(engine.meta),
                   validation_size=len(rows),weights=engine.gate["weights"])
    (OUT/"profile.json").write_text(json.dumps(profile,indent=2,allow_nan=False)+"\n")
    write(OUT/"validation_oof.csv",held)
    print(profile["temperatures"],profile["cutoffs"],Counter(r["reason"] for r in held))


if __name__=="__main__":
    main()
