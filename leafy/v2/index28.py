"""Rebuild cosine indexes using the pinned release and training-only field additions."""
import json
import faiss
import numpy as np

from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.features23 import BASE, cohort, sha
from leafy.v2.evidence26 import metadata_hash
from leafy.v2.features28 import ROOT, OUT, additions, validation
from leafy.v2.index23 import build_index
from leafy.v2.source24 import embeddings
from leafy.v2.ood24 import rows
from leafy.v2.ood25 import canonical, route
from leafy.v2.release import resolve_asset
from leafy.v2.tta25 import PARENT


def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    meta = json.loads(resolve_asset("training_meta").read_text())
    base = np.load(resolve_asset("clip_train"),allow_pickle=False)
    expected = {r["blob_sha"]:r["label"] for r in records(BASE) if r["split_v2"]=="train"}
    if len(meta)!=5411 or {r["blob_sha"]:r["label"] for r in meta}!=expected:
        raise ValueError("Release metadata drift")
    extra = rows(PARENT/"negative/field.csv")
    field = cohort()+rows(PARENT/"field.csv")+additions()
    known = [r for r in field if r["split"]=="train"]+[r for r in extra if route(r)=="known"]
    negative = [r for r in extra if route(r)=="negative"]
    val = validation()
    held = [r["key"] for r in val+extra if r["split"]=="validation"]
    keys = [r["blob_sha"] for r in meta]+[r["key"] for r in known+negative]+held
    if len(keys)!=len(set(keys)):
        raise ValueError("Overlapping reference, audit or validation keys")
    refs = [dict(key=r["blob_sha"],label=r["label"],bank="known") for r in meta]
    banks = {}
    for name,group in (("known",known),("negative",negative)):
        matrix = embeddings(group)
        training = [dict(blob_sha=r["key"],split_v2=r["split"]) for r in group]
        if name=="known":
            training = [dict(blob_sha=r["blob_sha"],split_v2="train") for r in meta]+training
            matrix = np.vstack([base,matrix])
        for r in group:
            label = canonical(r["label"])
            if (label in LABELS)!=(name=="known"):
                raise ValueError("Misrouted reference")
            refs.append(dict(key=r["key"],label=label,bank=name))
        index = build_index(training,matrix,held)
        path = ROOT/(name+".faiss")
        faiss.write_index(index,str(path))
        banks[name] = dict(size=index.ntotal,sha256=sha(path))
    embeddings(val)
    write(OUT/"references.csv",refs)
    banks["references"] = metadata_hash(refs)
    (OUT/"banks.json").write_text(json.dumps(banks,indent=2)+"\n")
    print(banks)


if __name__=="__main__":
    build()
