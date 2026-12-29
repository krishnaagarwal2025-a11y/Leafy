"""Freeze new single-label training and validation rows before model selection."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from leafy.cornell import fingerprint, records, write
from leafy.v2.features23 import ROOT, OUT

TARGETS = ("scab", "rust", "alternaria_leaf_spot")


def split(rows):
    """Hold out every fifth retained HF image and separate CITH time windows."""
    counts = Counter()
    for r in rows:
        label = r["label"]
        if label == "alternaria_leaf_spot":
            validation = "IMG2023102110" in r["row"]
        else:
            validation = counts[label] % 5 == 0
        r["split"] = "validation" if validation else "train"
        counts[label] += 1
    return rows


def screen(root=ROOT, destination=OUT, targets=TARGETS, previous=()):
    destination.mkdir(exist_ok=True, parents=True)
    manifests = [Path("results/data/processed/manifest.csv"), *Path("experiments/v2").rglob("manifest*.csv")]
    ref = [r for p in manifests for r in records(p)]
    pixels = {r["pixel_sha"] for r in ref}
    hashes = {int(r["dhash"],16) for r in ref}
    hashes.update(json.loads(Path("experiments/v2/cornell-dhash.json").read_text()))
    blocked = {r["sha256"] for r in records(Path("results/cornell/audit.csv"))}
    cache = root/"fingerprints.json"
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    def identify(path, expected=None):
        b = path.read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        if expected and sha != expected:
            raise ValueError(path)
        if sha not in saved:
            saved[sha] = fingerprint(b)
        return sha, *saved[sha]

    external = records(Path("../output/Leafy22-predictions.csv"))
    if len(external)!=437:
        raise ValueError("Missing prior evaluation files")
    for r in external:
        folder = dict(p="live-check",l="field30",f="compare21",g="compare22")[r["file"][0]]
        sha, px, variants = identify(Path("artifacts")/folder/r["file"],r["sha256"])
        blocked.add(sha)
        hashes.update(variants)
        pixels.add(px)
    v22 = json.loads(Path("artifacts/v22/fingerprints.json").read_text())
    for r in records(Path("experiments/v22/field.csv")):
        px, variants = v22[r["sha256"]]
        blocked.add(r["sha256"])
        hashes.update(variants)
        pixels.add(px)
    cache.write_text(json.dumps(saved))
    for version in previous:
        for r in records(Path("experiments")/version/"field.csv"):
            sha,px,variants = identify(Path("artifacts")/Path(version).parts[0]/(r["image_id"]+".jpg"),r["sha256"])
            blocked.add(sha)
            hashes.update(variants)
            pixels.add(px)
    out = []
    audit = Counter()
    for i,r in enumerate(json.loads((destination/"candidates.json").read_text())):
        if r["label"] not in targets:
            raise ValueError(r)
        path = root/(r["image_id"]+".jpg")
        if not path.exists():
            audit["missing_"+r["label"]] += 1
            continue
        sha,px,variants = identify(path)
        gap = min((a^b).bit_count() for a in variants for b in hashes)
        if gap<=6 or px in pixels or sha in blocked:
            audit["duplicate_"+r["label"]] += 1
            continue
        out.append(dict(**r,sha256=sha,min_distance=gap))
        pixels.add(px)
        hashes.update(variants)
        blocked.add(sha)
        if i%50==0:
            cache.write_text(json.dumps(saved))
            print(i,flush=True)
    cache.write_text(json.dumps(saved))
    counts = Counter((r["label"],r["split"]) for r in split(out))
    print(counts,audit)
    if any(counts[label,kind]<5 for label in targets for kind in ("train","validation")):
        raise ValueError("Incomplete class coverage")
    write(destination/"field.csv",out)
    (destination/"screen.json").write_text(json.dumps(dict(exclusions=audit,external=len(external),
        retained=len(out),minimum_distance=min(r["min_distance"] for r in out)),indent=2)+"\n")


if __name__=="__main__":
    screen()
