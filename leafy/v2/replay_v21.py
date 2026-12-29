"""Generate a resumable validation-only replay of the production four-view pipeline."""
import csv
import json
from pathlib import Path

from PIL import Image, ImageOps

from leafy.download import blob_hash
from leafy.v2.release import sha256_file

MANIFEST = Path("experiments/v2/expanded/manifest_6class.csv")
CACHE = Path("artifacts/v21/validation")


def validation():
    with MANIFEST.open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["split_v2"] == "validation"]
    if len(rows) != 812 or len({r["blob_sha"] for r in rows}) != 812:
        raise ValueError("Expected 812 unique validation images")
    return rows


def cache_dir():
    return CACHE / (sha256_file(MANIFEST)[:12] + "-" +
                    sha256_file(Path("experiments/v2/expanded/release_manifest.json"))[:12])


def collect():
    from leafy.v2.data import acquire, ROOT
    from leafy.v2.inference_v2 import V2Pipeline

    folder = cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    pipe = V2Pipeline()
    for i, row in enumerate(validation(), 1):
        dest = folder / (row["blob_sha"] + ".json")
        if dest.exists():
            continue
        acquire(row)
        path = ROOT / "raw" / row["path"]
        if blob_hash(path.read_bytes()) != row["blob_sha"]:
            raise ValueError(path)
        with Image.open(path) as image:
            result, _ = pipe.analyze(ImageOps.exif_transpose(image).convert("RGB"), use_tta=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, default=lambda x: x.item(), allow_nan=False), encoding="utf8")
        tmp.replace(dest)
        if i % 25 == 0 or i == 1:
            print(i, flush=True)


if __name__ == "__main__":
    collect()
