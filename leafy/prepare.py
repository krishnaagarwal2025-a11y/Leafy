"""Validate labeled images, remove duplicates, and create fixed stratified splits."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from leafy import LABELS


def image_fingerprints(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        pixels = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        thumbnail = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        values = list(thumbnail.getdata())
        # Difference hash summarizes coarse visual structure.
        difference = 0
        for y in range(8):
            for x in range(8):
                difference = (difference << 1) | int(values[y * 9 + x] > values[y * 9 + x + 1])
        return pixels, difference


def prepare(root, output, seed):
    with (root / "source_manifest.csv").open(newline="", encoding="utf-8") as file:
        source_rows = list(csv.DictReader(file))
    exact_groups = defaultdict(list)
    removed = Counter()
    for row in source_rows:
        if row["label"] not in LABELS:
            raise ValueError(f"Unknown label: {row['label']}")
        try:
            pixels, difference = image_fingerprints(root / row["path"])
        except (OSError, UnidentifiedImageError):
            removed["unreadable"] += 1
            continue
        exact_groups[pixels].append({**row, "pixel_sha": pixels, "dhash": difference})

    candidates = []
    for group in exact_groups.values():
        if len({row["label"] for row in group}) > 1:
            removed["conflicting_labels"] += len(group)
            continue
        removed["exact_duplicates"] += len(group) - 1
        candidates.append(group[0])

    # Remove conservative near-duplicates before assigning any split.
    candidates.sort(key=lambda row: (row["label"], row["source_path"]))
    duplicates = set()
    for index, row in enumerate(candidates):
        for other_index in range(index + 1, len(candidates)):
            other = candidates[other_index]
            if (row["dhash"] ^ other["dhash"]).bit_count() <= 2:
                if row["label"] != other["label"]:
                    duplicates.update((index, other_index))
                else:
                    duplicates.add(other_index)
    removed["near_duplicates_or_conflicts"] = len(duplicates)
    grouped = defaultdict(list)
    for index, row in enumerate(candidates):
        if index not in duplicates:
            grouped[row["label"]].append(row)

    rng = random.Random(seed)
    result = []
    for label in LABELS:
        rows = grouped[label]
        if len(rows) < 10:
            raise ValueError(f"Only {len(rows)} valid {label} images. Download a larger sample.")
        rng.shuffle(rows)
        validation_size = max(1, round(len(rows) * 0.15))
        test_size = max(1, round(len(rows) * 0.15))
        for index, row in enumerate(rows):
            split = "test" if index < test_size else "validation" if index < test_size + validation_size else "train"
            result.append({
                **{key: value for key, value in row.items() if key != "dhash"},
                "dhash": f"{row['dhash']:016x}",
                "split": split,
            })

    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    counts = {split: dict(Counter(row["label"] for row in result if row["split"] == split))
              for split in ("train", "validation", "test")}
    summary = {"seed": seed, "source_rows": len(source_rows), "removed": dict(removed), "counts": counts}
    (output / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/appleleaf9"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.root, args.output, args.seed)
