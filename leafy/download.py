"""Download a reproducible, class-balanced subset of AppleLeaf9."""

import argparse
import csv
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from leafy import SOURCE_LABELS

REPOSITORY = "JasonYangCode/AppleLeaf9"
REVISION = "0af37f2fe1a1ce068d03e607ff5c7fd3b334f1c2"
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def fetch(url):
    request = Request(url, headers={"User-Agent": "Leafy-research-dataset"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def blob_hash(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def download_subset(root, per_class, seed):
    root.mkdir(parents=True, exist_ok=True)
    url = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1"
    tree = json.loads(fetch(url))
    if tree.get("truncated"):
        raise RuntimeError("The source tree is incomplete.")

    rng = random.Random(seed)
    selected = []
    for source_label, label in SOURCE_LABELS.items():
        entries = [
            item for item in tree["tree"]
            if item["type"] == "blob"
            and item["path"].startswith(source_label + "/")
            and Path(item["path"]).suffix.lower() in EXTENSIONS
        ]
        entries.sort(key=lambda item: item["path"])
        if len(entries) < per_class:
            raise ValueError(f"{source_label} only has {len(entries)} images.")
        for item in rng.sample(entries, per_class):
            selected.append({
                "path": f"{label}/{item['sha']}{Path(item['path']).suffix.lower()}",
                "label": label,
                "source_path": item["path"],
                "source_revision": REVISION,
                "blob_sha": item["sha"],
            })

    def download(row):
        target = root / row["path"]
        if target.exists() and blob_hash(target.read_bytes()) == row["blob_sha"]:
            return
        source = quote(row["source_path"], safe="/")
        content = fetch(f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{source}")
        if blob_hash(content) != row["blob_sha"]:
            raise ValueError(f"Unexpected contents: {row['source_path']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(target)

    # Git blobs can appear under more than one original filename.
    unique_targets = {row["path"]: row for row in selected}
    with ThreadPoolExecutor(max_workers=8) as executor:
        for count, _ in enumerate(executor.map(download, unique_targets.values()), 1):
            if count % 50 == 0:
                print(f"Verified {count}/{len(unique_targets)} images", flush=True)

    manifest = root / "source_manifest.csv"
    with manifest.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    manifest.with_suffix(".tmp").replace(manifest)
    print(f"Recorded {len(selected)} source images in {manifest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/appleleaf9"))
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_class < 10:
        parser.error("--per-class must be at least 10")
    download_subset(args.root, args.per_class, args.seed)
