"""Screen supplementary PlantVillage photos against both prior cohorts."""
import random
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from leafy.cornell import records, write
from leafy.download import fetch
from leafy.v2.data import collect, inspect, screen, field_hashes

PV = "spMohanty/PlantVillage-Dataset"
REV = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
OUT = Path("experiments/v2/phase2")
FOLDERS = {
    "Apple___healthy": ("healthy",350),
    "Apple___Apple_scab": ("scab",120),
    "Apple___Cedar_apple_rust": ("rust",200),
    "Apple___Black_rot": ("black_rot",80),
}


def expand():
    base = records(OUT.parent/"manifest.csv")
    url = f"https://api.github.com/repos/{PV}"
    tree = json.loads(fetch(f"{url}/contents/raw/color?ref={REV}"))
    rows = []
    for folder,(label,n) in FOLDERS.items():
        sha = next(x["sha"] for x in tree if x["name"] == folder)
        files = json.loads(fetch(f"{url}/git/trees/{sha}"))
        if files["truncated"]:
            raise ValueError("Incomplete source index")
        pool = [x for x in files["tree"] if x["path"].lower().endswith((".jpg",".jpeg",".png"))]
        for x in random.Random(42).sample(pool,n):
            rows.append(dict(path=f"{label}/{x['sha']}.jpg",label=label,repo=PV,
                             source_path=f"raw/color/{folder}/{x['path']}",source_revision=REV,blob_sha=x["sha"]))
    collect(rows)
    with ThreadPoolExecutor(4) as pool:
        extra = list(pool.map(inspect,rows))
    expanded, removed = screen(base,extra,field_hashes())
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/"manifest.csv", [dict(r,repo=r.get("repo","JasonYangCode/AppleLeaf9")) for r in expanded])
    (OUT/"excluded.json").write_text(json.dumps(removed,indent=2))
    print(Counter(r["label"] for r in expanded if r["split"]=="train"),Counter(r["reason"] for r in removed))


if __name__=="__main__":
    expand()
