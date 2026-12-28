"""Materialize the V2.3 train and validation splits from the frozen manifests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from leafy.cornell import records, write
from leafy.v2.data import acquire
from leafy.v2.features23 import OUT, BASE
from leafy.v2.restore22 import restore_field


def manifest():
    rows = [dict(path="data/v2/raw/"+r["path"],label=r["label"],key=r["blob_sha"],
                 source="v2",split=r["split_v2"]) for r in records(BASE) if r["split_v2"]!="test"]
    for v in ("v22","v23"):
        for r in records(Path("experiments")/v/"field.csv"):
            rows.append(dict(path=f"artifacts/{v}/{r['image_id']}.jpg",label=r["label"],
                             key=r["sha256"],source=v,split=r["split"]))
    if len({r["key"] for r in rows})!=len(rows) or any(r["split"] not in ("train","validation") for r in rows):
        raise ValueError("Unexpected split or repeated key")
    return rows


def restore(full=False):
    base = [r for r in records(BASE) if r["split_v2"]=="validation" or (full and r["split_v2"]=="train")]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(acquire,base))
    for v in ("v22","v23"):
        restore_field(records(Path("experiments")/v/"field.csv"),Path("artifacts")/v)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true",help="Also fetch original training JPEGs for future CNN training")
    parser.add_argument("--manifest-only",action="store_true")
    args = parser.parse_args()
    write(OUT/"manifest.csv",manifest())
    if not args.manifest_only:
        restore(args.full)
