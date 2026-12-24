import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from leafy import SOURCE_LABELS
from leafy.download import EXTENSIONS, REPOSITORY, REVISION, blob_hash, fetch

ROOT = Path("data/v2")
LOCAL = threading.local()


def candidates(extra):
    tree = json.loads(
        fetch(
            f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1"
        )
    )
    if tree["truncated"] or extra < 1:
        raise ValueError("Need a complete tree and positive sample size")
    rng = random.Random(42)
    groups = []
    for folder, label in SOURCE_LABELS.items():
        pool = sorted(
            (
                i
                for i in tree["tree"]
                if i["type"] == "blob"
                and i["path"].startswith(folder + "/")
                and Path(i["path"]).suffix.lower() in EXTENSIONS
            ),
            key=lambda i: i["path"],
        )
        original = rng.sample(pool, 100)
        groups.append((label, original, pool))
    blocked = {i["sha"] for _, original, _ in groups for i in original}
    for label, original, pool in groups:
        available = [i for i in pool if i["sha"] not in blocked]
        random.Random(42).shuffle(available)
        for item in original + available[:extra]:
            yield {
                "path": f"{label}/{item['sha']}{Path(item['path']).suffix.lower()}",
                "label": label,
                "source_path": item["path"],
                "source_revision": REVISION,
                "blob_sha": item["sha"],
            }


def acquire(row):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    dest = ROOT / "raw" / row["path"]
    if dest.exists() and blob_hash(dest.read_bytes()) == row["blob_sha"]:
        return
    original = Path("data/raw/appleleaf9") / row["path"]
    if original.exists() and blob_hash(original.read_bytes()) == row["blob_sha"]:
        content = original.read_bytes()
    else:
        if not hasattr(LOCAL, "session"):
            LOCAL.session = requests.Session()
            LOCAL.session.mount(
                "https://",
                HTTPAdapter(
                    max_retries=Retry(
                        total=4,
                        backoff_factor=1,
                        status_forcelist=[429, 500, 502, 503, 504],
                    )
                ),
            )
        repo = row.get("repo", REPOSITORY)
        url = f"https://raw.githubusercontent.com/{repo}/{row['source_revision']}/" + quote(
            row["source_path"]
        )
        response = LOCAL.session.get(url, timeout=45)
        response.raise_for_status()
        content = response.content
    if blob_hash(content) != row["blob_sha"]:
        raise ValueError(row["path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(dest)


def collect(rows):
    unique = {r["path"]: r for r in rows}
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(acquire, unique.values()), 1):
            if i % 100 == 0:
                print(i, "/", len(unique), flush=True)


def field_hashes():
    """Use only pixels, never Cornell labels or predictions, to exclude overlap."""
    # All 1,821 Cornell photos in original order, including mixed diagnoses.
    path = Path("experiments/v2/cornell-dhash.json")
    hashes = json.loads(path.read_text())
    checksum = hashlib.sha256(json.dumps(hashes).encode()).hexdigest()
    if checksum != "4a9f295e09a65289e38977b6a5a889a4d53549aa1b7440ce87ef90f9dc4c4bc7":
        raise ValueError("Unexpected Cornell exclusion fingerprints")
    return hashes


def inspect(row):
    from leafy.cornell import fingerprint

    raw = (ROOT / "raw" / row["path"]).read_bytes()
    if blob_hash(raw) != row["blob_sha"]:
        raise ValueError("Image integrity check failed")
    pixel, hashes = fingerprint(raw)
    return dict(**row, pixel_sha=pixel, dhash=f"{hashes[0]:016x}", variants=hashes)


def close_match(variants, refs):
    return any((a ^ b).bit_count() <= 4 for a in variants for b in refs)


def screen(base, additions, field):
    protected = [int(r["dhash"], 16) for r in base]
    pixels = {r["pixel_sha"] for r in base}
    keep, excluded = [], []
    conflicts = set()
    for r in additions:
        variants = r.pop("variants")
        reason = None
        if r["pixel_sha"] in pixels or close_match(variants, protected):
            reason = "v1_overlap"
        elif close_match(variants, field):
            reason = "cornell_overlap"
        else:
            for other in keep:
                if close_match(variants, [int(other["dhash"], 16)]):
                    if other["label"] != r["label"]:
                        conflicts.add(other["path"])
                        reason = "conflict"
                    elif not reason:
                        reason = "duplicate"
        if reason:
            excluded.append({"path": r["path"], "reason": reason})
        else:
            keep.append(dict(**r, split="train"))
    excluded.extend({"path": p, "reason": "conflict"} for p in sorted(conflicts))
    return base + [r for r in keep if r["path"] not in conflicts], excluded


def prepare(rows):
    from collections import Counter

    from leafy.cornell import records, write

    base = records(Path("results/data/processed/manifest.csv"))
    known = {r["path"] for r in rows}
    if any(r["path"] not in known for r in base):
        raise ValueError("V1 source mismatch")
    with ThreadPoolExecutor(4) as pool:
        inspected = list(pool.map(inspect, rows))
    indexed = {r["path"]: r for r in inspected}
    for r in base:
        if r["pixel_sha"] != indexed[r["path"]]["pixel_sha"]:
            raise ValueError("Pinned V1 pixels differ")
    old = original_paths(rows)
    candidates_new = [r for r in inspected if r["source_path"] not in old]
    expanded, removed = screen(base, candidates_new, field_hashes())
    if len(expanded) == len(base):
        raise ValueError("No new training images")
    write(ROOT / "manifest.csv", expanded)
    (ROOT / "excluded.json").write_text(json.dumps(removed, indent=2))
    print(Counter(r["label"] for r in expanded if r["split"] == "train"))
    print(Counter(r["reason"] for r in removed))


def original_paths(rows):
    from collections import defaultdict

    counts = defaultdict(int)
    paths = set()
    for r in rows:
        counts[r["label"]] += 1
        if counts[r["label"]] <= 100:
            paths.add(r["source_path"])
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", type=int, default=250)
    rows = list(candidates(parser.parse_args().extra))
    collect(rows)
    prepare(rows)
