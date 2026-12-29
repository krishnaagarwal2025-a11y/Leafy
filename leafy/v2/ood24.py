"""Open-set CLIP gate with independent positive and negative reference banks."""
import json
import faiss
import numpy as np

from leafy.cornell import records
from leafy.v2.features23 import ROOT as OLD, OUT as PRIOR, cohort, sha
from leafy.v2.field24 import ROOT, OUT
from leafy.v2.index23 import vectors


def rows(path):
    return [dict(key=r["sha256"], path=ROOT/(r["image_id"]+".jpg"), source="v24",
                 split=r["split"], label=r["label"]) for r in records(path)]


def scores(q, known, other):
    q=np.ascontiguousarray(q,dtype=np.float32)
    if q.ndim!=2 or q.shape[1]!=512 or not np.allclose(np.linalg.norm(q,axis=1),1,atol=.001):
        raise ValueError("Invalid CLIP query")
    positive=known.search(q,5)[0]
    negative=other.search(q,3)[0]
    return positive[:,0], positive[:,:3].mean(1)-negative.mean(1)


def reject(values, profile):
    peak,margin=values
    return (peak < profile["floor"]) | (margin < profile["margin"])


def fit(values):
    peak,margin=values
    return dict(floor=float(np.quantile(peak,.05)),margin=float(np.quantile(margin,.05)))


def main():
    faiss.omp_set_num_threads(2)
    old=json.loads((PRIOR/"profile.json").read_text())
    if sha(OLD/"train.faiss")!=old["index_sha256"] or sha(OLD/"training.json")!=old["meta_sha256"]:
        raise ValueError("Unexpected parent index")
    known=faiss.read_index(str(OLD/"train.faiss"))
    other=faiss.IndexFlatIP(512)
    new=rows(OUT/"field.csv")
    negative=rows(OUT/"negative/field.csv")
    validation=[r for r in cohort()+new if r["split"]=="validation"]
    keys=[r["blob_sha"] for r in json.loads((OLD/"training.json").read_text())]
    keys.extend(r["key"] for r in new+negative+cohort() if r["split"]=="validation" or r["source"]=="v24")
    if len(keys)!=len(set(keys)):
        raise ValueError("Reference overlap")
    for bank,group in ((known,new),(other,negative)):
        bank.add(vectors([r for r in group if r["split"]=="train"]))
    values=scores(vectors(validation),known,other)
    profile=fit(values)
    for name,bank in (("known",known),("negative",other)):
        path=ROOT/(name+".faiss")
        faiss.write_index(bank,str(path))
        profile[name]=dict(size=bank.ntotal,sha256=sha(path))
    (OUT/"gate.json").write_text(json.dumps(profile,indent=2)+"\n")
    held=[r for r in negative if r["split"]=="validation"]
    mask=reject(scores(vectors(held),known,other),profile)
    report=dict(validation=len(validation),validation_rejected=int(reject(values,profile).sum()),
                unknown=len(held),unknown_rejected=int(mask.sum()))
    for label in sorted({r["label"] for r in held}):
        group=[bool(m) for r,m in zip(held,mask) if r["label"]==label]
        report[label]=dict(total=len(group),rejected=sum(group))
    print(profile,report)
    (OUT/"gate_check.json").write_text(json.dumps(report,indent=2)+"\n")


class Gate:
    def __init__(self):
        self.profile=json.loads((OUT/"gate.json").read_text())
        self.banks=[]
        for name in ("known","negative"):
            path=ROOT/(name+".faiss")
            if sha(path)!=self.profile[name]["sha256"]:
                raise ValueError("Changed reference bank")
            self.banks.append(faiss.read_index(str(path)))

    def __call__(self, embeddings):
        return reject(scores(embeddings,*self.banks),self.profile)


if __name__=="__main__":
    main()
