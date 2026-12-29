"""Label-aligned V2.5 FAISS evidence, with no query label available to the policy."""
import json
from pathlib import Path

import numpy as np
from leafy import LABELS
from leafy.cornell import records
from leafy.v2.ood25 import load_gate, level, scores
from leafy.v2.tta25 import PARENT, OUT as V25, digest

K = 7


def references():
    old = json.loads(Path("experiments/v23/profile.json").read_text())
    path = Path("artifacts/v23/training.json")
    if digest(path) != old["meta_sha256"]:
        raise ValueError("V2.3 reference order changed")
    meta = [(r["blob_sha"],r["label"]) for r in json.loads(path.read_text()) if r["split_v2"]=="train"]
    meta.extend((r["sha256"],r["label"]) for r in records(PARENT/"field.csv") if r["split"]=="train")
    meta.extend((r["sha256"],r["label"]) for r in records(V25/"references.csv")
                if r["role"]=="known" and r["split"]=="train")
    if len(set(key for key,_ in meta))!=len(meta) or any(label not in LABELS for _,label in meta):
        raise ValueError("Duplicate or unsupported neighbor")
    return meta


def metadata_hash(meta):
    import hashlib
    return hashlib.sha256(json.dumps(meta,separators=(",",":")).encode()).hexdigest()


class Evidence:
    def __init__(self):
        self.gate,self.banks = load_gate()
        self.meta = references()
        if self.banks[0].ntotal != len(self.meta):
            raise ValueError("Reference metadata size mismatch")
        self.keys = {k for k,_ in self.meta}

    def query(self, vectors, keys=None):
        if keys is not None and (len(keys)!=len(vectors) or self.keys.intersection(keys)):
            raise ValueError("Query overlap with positive reference index")
        vectors = np.ascontiguousarray(vectors,dtype=np.float32)
        peak,margin = scores(vectors,*self.banks)
        sims,ids = self.banks[0].search(vectors,K)
        result = []
        for p,m,dist,indices in zip(peak,margin,sims,ids,strict=True):
            if len(set(indices))!=K or min(indices)<0 or not np.isfinite(dist).all():
                raise ValueError("Incomplete neighbor evidence")
            labels = [self.meta[i][1] for i in indices]
            weights = np.exp((dist.astype(np.float64)-dist.max())/.04)
            weights /= weights.sum()
            support = {label:min(1.,float(sum(w for w,l in zip(weights,labels) if l==label))) for label in LABELS}
            result.append(dict(state=level(p,m,self.gate),peak=float(p),margin=float(m),
                               votes={l:labels.count(l) for l in LABELS},support=support,
                               neighbors=[dict(key=self.meta[i][0],label=l,similarity=float(s))
                                          for i,l,s in zip(indices,labels,dist)]))
        return result
