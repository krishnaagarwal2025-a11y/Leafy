"""Cornell Plant Pathology 2020 field validation with frozen AppleLeaf9 models."""

import csv
import hashlib
import io
import json
import shutil
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.consensus import MODELS
from leafy.reevaluate import assess, decide, evidence, report

DATA = Path("data/cornell")
OUT = Path("results/cornell")
FROZEN = Path("results/frozen")
BASE = Path("results/artifacts")
SHARED = ("healthy", "rust", "scab")
SOURCE = "InriaXagriscienceFM/apple_plant_pathology_2020_fgvc7_classification"
REV = "7635bc2638ff7b7ab056c8111744810f7d38f6d0"
DIGEST = "b3298770d70c98b55efa63b1bbf3e3a8a13356f48047dbb7ad5e908545239f01"


def download(url, path, digest):
    def valid(target):
        if not target.exists():
            return False
        with target.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == digest
    if valid(path):
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as r, part.open("wb") as f:
                shutil.copyfileobj(r, f, length=1024*1024)
            if not valid(part):
                raise ValueError("Checksum mismatch for " + path.name)
            part.replace(path)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def records(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def images():
    import pyarrow.parquet as pq
    path = DATA / "train.parquet"
    download(f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/data/train-00000-of-00001.parquet",
             path, DIGEST)
    table = pq.ParquetFile(path)
    names = json.loads(table.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    if names != ["healthy", "multiple_diseases", "rust", "scab"] or table.metadata.num_rows != 1821:
        raise ValueError("Unexpected Cornell dataset schema")
    for batch in table.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            yield names[row["label"]], row["image"]["bytes"]


def fingerprint(content):
    with Image.open(io.BytesIO(content)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        pixels = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        differences = []
        for thumb in (small, ImageOps.mirror(small), ImageOps.flip(small), ImageOps.flip(ImageOps.mirror(small))):
            a = np.asarray(thumb)
            differences.append(int.from_bytes(np.packbits(a[:, :-1] > a[:, 1:]).tobytes(), "big"))
        return pixels, differences


def audit():
    internal = records(Path("results/data/processed/manifest.csv"))
    if Counter(r["split"] for r in internal) != {"train": 418, "validation": 90, "test": 90}:
        raise ValueError("Expected original split")
    pixels = {r["pixel_sha"]: r for r in internal}
    refs = [(int(r["dhash"], 16), r) for r in internal]
    seen, audit_rows, candidates = [], [], []
    for i, (label, content) in enumerate(images()):
        if i % 200 == 0:
            print("Checking image", i, flush=True)
        digest = hashlib.sha256(content).hexdigest()
        row = dict(image_id=f"cornell_{i:04d}", sha256=digest, label=label, status="eligible",
                   match="", matched_split="", distance="")
        audit_rows.append(row)
        if label not in SHARED:
            row["status"] = "mixed"
            continue
        pixel, hashes = fingerprint(content)
        if pixel in pixels:
            match = pixels[pixel]
            row.update(status="pixel_overlap", match=match["path"], matched_split=match["split"], distance=0)
            continue
        distance, j = min(((d ^ h).bit_count(), j) for j, (d, _) in enumerate(refs) for h in hashes)
        if distance <= 4:
            match = refs[j][1]
            row.update(status="near_overlap", match=match["path"], matched_split=match["split"], distance=distance)
            continue
        for d, previous in seen:
            distance = min((d ^ h).bit_count() for h in hashes)
            if distance <= 4:
                row.update(status="within_cornell", match=previous["image_id"], distance=distance)
                if previous["label"] != label:
                    previous["status"] = "conflicting_duplicate"
        seen.append((hashes[0], row))
        if row["status"] == "eligible":
            (DATA / (row["image_id"] + ".jpg")).write_bytes(content)
            candidates.append(row)
    eligible = [r for r in candidates if r["status"] == "eligible"]
    if len(audit_rows) != 1821 or set(r["label"] for r in eligible) != set(SHARED):
        raise ValueError("Incomplete Cornell screening")
    write(OUT / "audit.csv", audit_rows)
    summary = dict(source=SOURCE, revision=REV, sha256=DIGEST, total=len(audit_rows),
                   counts=Counter(r["status"] for r in audit_rows),
                   matched_split=Counter(r["matched_split"] for r in audit_rows if r["matched_split"]),
                   eligible=Counter(r["label"] for r in eligible))
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary, flush=True)
    return [{"path": r["image_id"]+".jpg", "split": "external", "true_label": r["label"]} for r in eligible]


def retrieve(queries):
    import faiss
    from leafy.retrieval import MODEL, REVISION, encode, search
    for filename, checksum in {
        "config.json": "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
        "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
        "pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    }.items():
        download(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{filename}",
                 Path("artifacts/clip") / filename, checksum)
    training = read(BASE / "retrieval/training.json")
    vectors = np.load(FROZEN / "clip_train.npy", allow_pickle=False)
    if (vectors.shape != (418, 512) or not np.allclose(np.linalg.norm(vectors, axis=1), 1)
            or any(r["split"] != "train" for r in training)):
        raise ValueError("Unexpected training index")
    index = faiss.IndexFlatIP(512)
    index.add(vectors)
    hits = search(index, training, encode([DATA/q["path"] for q in queries]), 5)
    for q, neighbors in zip(queries, hits):
        q["neighbors"] = neighbors
    (OUT / "neighbors.json").write_text(json.dumps(queries, indent=2)+"\n")


def probabilities(head, features):
    from scipy.special import softmax
    x = (features - head["mean"]) / head["scale"]
    return softmax(x @ head["coef"].T + head["intercept"], axis=1)


def infer(model, cases, second=False):
    import torch
    from torchvision.transforms.functional import normalize, to_tensor
    from leafy.baseline import make_encoder

    head = dict(np.load(FROZEN / (model + ".npz"), allow_pickle=False))
    if set(head["labels"]) != set(LABELS):
        raise ValueError("Wrong classifier")
    encoder, transform = make_encoder(model)
    size = transform.crop_size[0]
    output = {}
    for start in range(0, len(cases), 8):
        batch = cases[start:start+8]
        tensors = []
        for case in batch:
            with Image.open(DATA / case["path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                if second:
                    full = ImageOps.pad(image, (size, size), color=(124, 116, 104))
                    x = normalize(to_tensor(full), transform.mean, transform.std)
                    tensors.extend([x, x.flip(-1)])
                else:
                    tensors.append(transform(image))
        with torch.inference_mode():
            features = encoder(torch.stack(tensors)).numpy()
        scores = probabilities(head, features).reshape(len(batch), -1, len(LABELS))
        for case, matrix in zip(batch, scores):
            views = [dict(zip(head["labels"].tolist(), map(float, v))) for v in matrix]
            if second:
                case[model + "_views"] = views
            else:
                p = views[0]
                output[case["path"]] = dict(predicted_label=max(p, key=p.get), confidence=max(p.values()))
        if start % 200 == 0:
            print(model, "review" if second else "initial", start, "/", len(cases), flush=True)
    return output


def scores(data, field):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    accepted = [r for r in data if r[field]]
    y = [r["true_label"] for r in accepted]
    p = [r[field] for r in accepted]
    if not set(y) <= set(SHARED) or not set(p) <= set(LABELS):
        raise ValueError("Unknown label")
    return dict(total=len(data), accepted=len(p), coverage=len(p)/len(data),
                accuracy=accuracy_score(y, p) if p else None,
                macro_f1=f1_score(y, p, labels=SHARED, average="macro", zero_division=0) if p else None,
                outside_shared=sum(v not in SHARED for v in p),
                per_class=classification_report(y, p, labels=SHARED, zero_division=0, output_dict=True),
                confusion_labels=LABELS, confusion_matrix=confusion_matrix(y, p, labels=LABELS).tolist())


def evaluate(queries):
    from leafy.trust import trust_profile
    predictions = {m: infer(m, queries) for m in MODELS}
    profiles = {}
    for m in MODELS:
        source = records(BASE / "baselines" / m / "six_class/predictions.csv")
        profiles[m] = trust_profile(source)
    frozen = read(BASE / "reevaluation/metrics.json")
    cases = [evidence(q, predictions, profiles) for q in queries]
    selected = [c for c in cases if c["revisit"]]
    if selected:
        for model in MODELS:
            infer(model, selected, True)
    decisions = []
    for c, q in zip(cases, queries):
        assess(c, profiles, frozen["primary"])
        d = decide(c, frozen["risk_threshold"])
        votes = Counter()
        for hit in q["neighbors"]:
            votes[hit["label"]] += hit["similarity"]
        d["retrieval"] = max(LABELS, key=lambda k: votes[k])
        d["true_label"] = q["true_label"]
        decisions.append(d)
    write(OUT / "decisions.csv", decisions)
    summary = dict(primary=frozen["primary"], threshold=frozen["risk_threshold"], review=report(decisions),
                   field={m: scores(decisions, m) for m in (*MODELS, "retrieval", "final")})
    # Compare like-for-like original test labels, with all six outputs still allowed.
    original = [r for r in records(BASE / "reevaluation/decisions.csv")
                if r["split"] == "test" and r["true_label"] in SHARED]
    if len(original) != 45:
        raise ValueError("Missing internal reference")
    summary["internal"] = {m: scores(original, m) for m in (*MODELS, "final")}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def document(metrics):
    audit_info = read(OUT / "audit.json")
    counts = audit_info["counts"]
    def pct(v):
        return "N/A" if v is None else f"{v:.2%}"
    lines = ["# Cornell Plant Pathology 2020 field evaluation", "",
             "This evaluates the frozen CNN pair and training-only CLIP retrieval. "
             "The labeled competition training partition serves only as a field evaluation set. "
             "The competition test labels are unavailable.", "",
             f"Of {audit_info['total']} photos, {counts.get('mixed',0)} had mixed diagnoses. "
             f"Screening excluded {sum(audit_info['matched_split'].values())} exact or near matches to "
             "AppleLeaf9 and removed duplicate or conflicting Cornell photos.", "",
             "Eligible images by class — " + ", ".join(f"{k} {audit_info['eligible'][k]}" for k in SHARED) + ".",
             "", "| Set | Method | Accepted / total | Coverage | Accuracy | Macro-F1 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for group in ("internal", "field"):
        for name, s in metrics[group].items():
            lines.append(f"| {group} | {name} | {s['accepted']}/{s['total']} | {pct(s['coverage'])} | "
                         f"{pct(s['accuracy'])} | {pct(s['macro_f1'])} |")
    r = metrics["review"]
    lines += ["", f"On the same accepted field images, accuracy moved from {pct(r['initial_accuracy_on_accepted'])} "
              f"to {pct(r['final_accuracy_on_accepted'])}. The controller revised {r['revised']} decisions and "
              f"deferred {r['deferred']} for human review.", "",
              "All six outputs remain possible. Predictions outside the three shared diagnoses count as errors. "
              "Macro-F1 averages the shared classes. Internal and field class proportions differ. "
              "The primary model, trust profiles and risk cutoff were fixed using Leafy validation data.", "",
              "AppleLeaf9 incorporates related source material. Exact pixel matching and 64-bit difference "
              "hash screening (distance ≤4, including flips) reduce overlap but cannot prove orchard, leaf or "
              "source independence. Treat this as a screened field evaluation.", "",
              "[Source paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526434/) · "
              f"[Pinned mirror](https://huggingface.co/datasets/{SOURCE}/tree/{REV}) · "
              "[Audit](audit.json) · [Exclusions](audit.csv) · [Metrics](metrics.json) · [Decisions](decisions.csv)"]
    (OUT / "README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    queries = audit()
    retrieve(queries)
    document(evaluate(queries))
