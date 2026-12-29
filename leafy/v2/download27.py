"""Sample single-label field photographs from later Plant Pathology 2021 rows."""
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from leafy.v2 import download24 as dl
from leafy.cornell import records

ROOT = Path("artifacts/v27")
OUT = Path("experiments/v27")


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    dl.d = ROOT
    prior = {r["image_id"] for v in ("v22","v23","v24","v24/negative")
             for r in records(Path("experiments")/v/"field.csv")}
    with ThreadPoolExecutor(5) as pool:
        dl.lookup = {x["row_idx"]:x["row"] for batch in pool.map(dl.page,range(125,176)) for x in batch}
        jobs = []
        for label,limit in (("healthy",300),("rust",510),("scab",300)):
            batch = [dict(row=i,image_id=r["image_id"],label=label,revision=dl.REV)
                     for i,r in dl.lookup.items() if r["label_names"]==[label] and r["image_id"] not in prior]
            print(label,len(batch),flush=True)
            random.Random(27).shuffle(batch)
            jobs.extend(batch[:limit])
        if not jobs:
            raise ValueError("No candidates available")
        random.Random(27).shuffle(jobs)
        (OUT/"candidates.json").write_text(json.dumps(jobs,indent=1))
        print("downloaded",sum(pool.map(dl.fetch,jobs)),flush=True)


if __name__=="__main__":
    main()
