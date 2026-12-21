"""Build a training-only CLIP index and retrieve labeled neighbors."""

import argparse
import csv
import json
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from leafy import LABELS

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
OUTPUT = Path("artifacts/retrieval")
ROOT = Path("data/raw/appleleaf9")
MANIFEST = Path("data/processed/manifest.csv")


def encode(paths, batch_size=8):
    local = Path("artifacts/clip")
    source = local if (local / "pytorch_model.bin").is_file() else MODEL
    processor = CLIPImageProcessor.from_pretrained(source, revision=REVISION)
    model = CLIPVisionModelWithProjection.from_pretrained(source, revision=REVISION)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
            pixels = processor(images=images, return_tensors="pt").pixel_values
            features = model(pixel_values=pixels.to(device)).image_embeds
            batches.append(features.float().cpu().numpy())
            if start % 80 == 0:
                print(f"Encoded {start + len(images)}/{len(paths)} images", flush=True)
    vectors = np.concatenate(batches)
    if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
        raise ValueError("Invalid CLIP embedding")
    faiss.normalize_L2(vectors)
    return vectors


def search(index, training, queries, k):
    if not 1 <= k <= len(training) or index.ntotal != len(training):
        raise ValueError("Check k and the number of indexed training images.")
    scores, positions = index.search(queries, k)
    return [
        [
            {"path": training[i]["path"], "label": training[i]["label"], "similarity": float(score)}
            for score, i in zip(row_scores, row_positions)
        ]
        for row_scores, row_positions in zip(scores, positions)
    ]


def build():
    with MANIFEST.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    if {row["split"] for row in records} != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test splits")
    for field in ("path", "pixel_sha"):
        if len({row[field] for row in records}) != len(records):
            raise ValueError(f"Duplicate {field} in manifest")
    if any(row["label"] not in LABELS for row in records):
        raise ValueError("Unknown class in manifest")
    training = [row for row in records if row["split"] == "train"]
    held_out = [row for row in records if row["split"] != "train"]
    vectors = encode([ROOT / row["path"] for row in training + held_out])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors[:len(training)])
    neighbors = search(index, training, vectors[len(training):], 5)
    results = [
        {"path": row["path"], "split": row["split"], "true_label": row["label"], "neighbors": hits}
        for row, hits in zip(held_out, neighbors)
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(OUTPUT / "train.faiss"))
    (OUTPUT / "training.json").write_text(json.dumps(training, indent=2), encoding="utf-8")
    (OUTPUT / "neighbors.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Indexed {index.ntotal} training images and queried {len(results)} held-out images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, help="Search a saved index with a new photo")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.query:
        index = faiss.read_index(str(OUTPUT / "train.faiss"))
        training = json.loads((OUTPUT / "training.json").read_text(encoding="utf-8"))
        print(json.dumps(search(index, training, encode([args.query]), 5)[0], indent=2))
    else:
        build()
