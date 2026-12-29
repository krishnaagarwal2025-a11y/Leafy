"""Rebuild exact cosine retrieval with frozen V2 features plus new training rows."""
import json
from pathlib import Path

import faiss
import numpy as np

from leafy.cornell import records
from leafy.v2.features23 import ROOT, BASE, OUT, cohort, photo, sha
from leafy.v2.release import resolve_asset


def vectors(rows):
    import torch
    from leafy.retrieval import MODEL, REVISION, CLIPImageProcessor, CLIPVisionModelWithProjection
    folder = ROOT/"clip"/REVISION
    folder.mkdir(parents=True,exist_ok=True)
    pending = [r for r in rows if not (folder/(r["key"]+".npy")).exists()]
    if pending:
        torch.set_num_threads(2)
        local = Path("artifacts/clip")
        source = local if (local/"pytorch_model.bin").exists() else MODEL
        processor = CLIPImageProcessor.from_pretrained(source,revision=REVISION)
        model = CLIPVisionModelWithProjection.from_pretrained(source,revision=REVISION).eval()
        with torch.inference_mode():
            for i in range(0,len(pending),4):
                batch = pending[i:i+4]
                pixels = processor(images=[photo(r) for r in batch],return_tensors="pt").pixel_values
                vec = model(pixel_values=pixels).image_embeds.float().numpy()
                faiss.normalize_L2(vec)
                for r,v in zip(batch,vec):
                    np.save(folder/(r["key"]+".npy"),v)
                if i%100==0:
                    print("CLIP",i,len(pending),flush=True)
    return np.stack([np.load(folder/(r["key"]+".npy"),allow_pickle=False) for r in rows])


def build_index(training, matrix, validation_keys):
    keys = [r["blob_sha"] for r in training]
    if (len(set(keys)) != len(keys) or set(keys).intersection(validation_keys)
            or any(r["split_v2"] != "train" for r in training)):
        raise ValueError("Only distinct training images allowed")
    if (matrix.shape != (len(keys),512) or not np.isfinite(matrix).all()
            or not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=.001)):
        raise ValueError("Expected unit CLIP embeddings")
    index = faiss.IndexFlatIP(512)
    index.add(np.ascontiguousarray(matrix,dtype=np.float32))
    return index


def build():
    rows = cohort()
    meta = json.loads(resolve_asset("training_meta").read_text())
    existing = np.load(resolve_asset("clip_train"),allow_pickle=False).astype(np.float32)
    expected = {r["blob_sha"]:r["label"] for r in records(BASE) if r["split_v2"]=="train"}
    if len(meta)!=5411 or {r["blob_sha"]:r["label"] for r in meta}!=expected:
        raise ValueError("V2 release and frozen split disagree")
    train = [r for r in rows if r["split"]=="train"]
    val = [r for r in rows if r["split"]=="validation"]
    for r in train:
        meta.append(dict(blob_sha=r["key"],label=r["label"],path=r["path"].as_posix(),
                         repo="local-field",split_v2="train",source=r["source"]))
    matrix = np.vstack((existing,vectors(train)))
    index = build_index(meta,matrix,{r["key"] for r in val})
    faiss.write_index(index,str(ROOT/"train.faiss"))
    (ROOT/"training.json").write_text(json.dumps(meta))
    q = vectors(val)
    faiss.omp_set_num_threads(3)
    distances,indices = index.search(q,5)
    if not np.allclose(distances,(q[:,None,:]*matrix[indices]).sum(-1),atol=1e-5):
        raise ValueError("FAISS similarity mismatch")
    hits = {r["key"]:[dict(blob_sha=meta[j]["blob_sha"],label=meta[j]["label"],similarity=float(s))
                       for j,s in zip(js,ds)] for r,js,ds in zip(val,indices,distances)}
    (ROOT/"hits.json").write_text(json.dumps(hits))
    print("train",index.ntotal,"validation",len(hits))


if __name__=="__main__":
    import sys
    if "--base" in sys.argv:
        vectors(cohort(False))
    else:
        build()
