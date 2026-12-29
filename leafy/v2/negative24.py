"""Collect separate negative examples for open-set rejection only."""
import random
import json
from concurrent.futures import ThreadPoolExecutor
from leafy.v2 import download24 as dl

def main():
    out=dl.out/"negative"
    out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        dl.lookup={r["row_idx"]:r["row"] for page in pool.map(lambda i:dl.page(i,True),range(65,80)) for r in page}
    jobs=[]
    for label in ("frog_eye_leaf_spot","complex"):
        batch=[dict(row=i,image_id=r["image_id"],label=label,revision=dl.REV)
               for i,r in dl.lookup.items() if r["label_names"]==[label]]
        jobs+=random.Random(24).sample(batch,min(len(batch),90))
        if len(batch)<40:raise ValueError("Insufficient negative candidates")
    (out/"candidates.json").write_text(json.dumps(jobs,indent=1))
    with ThreadPoolExecutor(4) as pool:
        print(sum(pool.map(dl.fetch,jobs)))

if __name__=="__main__":
    main()
