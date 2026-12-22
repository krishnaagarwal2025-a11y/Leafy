"""Single-photo Leafy inference. Run from the repository root."""

import argparse
import base64
import io
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.consensus import MODELS
from leafy.reevaluate import assess, decide, evidence

RESULTS = Path("results")
PHOTO_ROOT = Path("data/raw/appleleaf9")
MAX_BYTES = 12 * 1024 * 1024


def read_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Select a JPEG, PNG or WebP image up to 12 MB.")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > 24_000_000 or min(image.size) < 32:
                raise ValueError("Use a photo at least 32 pixels on each side and at most 24 megapixels.")
            # The CNNs resize the short side before cropping, which can expand panoramas enormously.
            if max(image.size) > 8 * min(image.size):
                raise ValueError("Crop the photo around one leaf to an aspect ratio of 8:1 or narrower.")
            if getattr(image, "is_animated", False):
                raise ValueError("Choose a single still photo.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("This file could not be decoded as a safe still photo.") from exc


def reference(record):
    """Read or fetch only a pinned public example, verifying its original Git blob."""
    from leafy.download import REVISION, REPOSITORY, blob_hash, fetch
    target = PHOTO_ROOT / record["path"]
    if not target.resolve().is_relative_to(PHOTO_ROOT.resolve()) or record["source_revision"] != REVISION:
        raise ValueError("Unexpected example source")
    if target.is_file():
        data = target.read_bytes()
    else:
        data = fetch(f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/" +
                     quote(record["source_path"], safe="/"))
    if blob_hash(data) != record["blob_sha"]:
        raise ValueError("Example image checksum mismatch")
    return data


def gradcam(activation, score, size):
    import torch
    from torch.nn.functional import interpolate
    gradient, = torch.autograd.grad(score, activation)
    weights = gradient.mean(dim=(-2, -1), keepdim=True)
    heat = (weights * activation.detach()).sum(dim=1, keepdim=True).relu()
    heat = interpolate(heat, size=size, mode="bilinear", align_corners=False)[0, 0]
    return (heat / heat.max().clamp_min(1e-12)).cpu().numpy()


def overlay(crop, heat, opacity=.65):
    from matplotlib import colormaps
    colors = colormaps["inferno"](heat)[..., :3] * 255
    alpha = (opacity * np.sqrt(heat))[..., None]
    return Image.fromarray(np.rint(np.asarray(crop)*(1-alpha) + colors*alpha).clip(0,255).astype("uint8"))


def cnn_prediction(model, transform, head, image):
    """Differentiate the standardized fitted classifier logit, before softmax."""
    import torch
    from torchvision.transforms.functional import to_pil_image
    x = transform(image)
    with torch.no_grad():
        if hasattr(model, "features"):
            features = model.features(x[None])
        else:
            features = model.maxpool(model.relu(model.bn1(model.conv1(x[None]))))
            for block in (model.layer1, model.layer2, model.layer3, model.layer4):
                features = block(features)
    with torch.enable_grad():
        activation = features.detach().requires_grad_(True)
        pooled = model.avgpool(activation).flatten(1).double()
        scaled = (pooled - head["mean"]) / head["scale"]
        logits = (scaled @ head["coef"].T + head["intercept"])[0]
        target = int(logits.argmax())
        scores = logits.detach().softmax(0).tolist()
        heat = gradcam(activation, logits[target], x.shape[-2:])
    label = head["labels"][target]
    crop = x * x.new_tensor(transform.std)[:, None, None] + x.new_tensor(transform.mean)[:, None, None]
    return (dict(predicted_label=label, confidence=scores[target],
                 probabilities=dict(zip(head["labels"], scores))),
            (to_pil_image(crop.clamp(0, 1)), heat))


def explain(case, decision):
    if decision["action"] == "defer":
        return "Evidence remains conflicting. A person should inspect the leaf before assigning a label."
    if decision["action"] == "revise":
        return "A different class won the second pass by the required margin, with support from at least two views and 60% of the weighted neighbor vote."
    if case["revisit"]:
        return "The second look did not meet all conditions to change the primary prediction or defer it."
    return "Both models agreed and passed the confidence and retrieval checks."


class Pipeline:
    def __init__(self):
        import faiss
        import torch
        from leafy.baseline import make_encoder
        from leafy.retrieval import MODEL, REVISION, CLIPImageProcessor, CLIPVisionModelWithProjection
        torch.set_num_threads(min(4, torch.get_num_threads()))
        frozen = RESULTS / "frozen"
        self.models = {}
        for m in MODELS:
            previous = torch.hub.get_dir()
            local = Path("artifacts/torch/hub")
            try:
                if m == "resnet18" and (local/"checkpoints/resnet18-f37072fd.pth").exists():
                    torch.hub.set_dir(str(local))
                model, transform = make_encoder(m)
            finally:
                torch.hub.set_dir(previous)
            with np.load(frozen / (m + ".npz"), allow_pickle=False) as arrays:
                head = {k: torch.from_numpy(arrays[k]).double() for k in ("coef","mean","scale","intercept")}
                head["labels"] = arrays["labels"].tolist()
            if set(head["labels"]) != set(LABELS):
                raise ValueError("Unexpected classifier labels")
            self.models[m] = model.requires_grad_(False), transform, head
        local = Path("artifacts/clip")
        src = local if (local/"pytorch_model.bin").exists() else MODEL
        self.processor = CLIPImageProcessor.from_pretrained(src, revision=REVISION)
        self.clip = CLIPVisionModelWithProjection.from_pretrained(src, revision=REVISION).eval()
        self.training = json.loads((RESULTS/"artifacts/retrieval/training.json").read_text())
        vectors = np.load(frozen/"clip_train.npy", allow_pickle=False)
        if vectors.shape != (418,512) or len(self.training) != 418 or any(
                r["split"] != "train" for r in self.training):
            raise ValueError("Expected the original 418 training embeddings")
        self.index = faiss.IndexFlatIP(512)
        self.index.add(vectors)
        self.profiles = json.loads((RESULTS/"artifacts/trust/profiles.json").read_text())
        self.settings = json.loads((RESULTS/"artifacts/reevaluation/metrics.json").read_text())

    def neighbors(self, image):
        import faiss
        import torch
        from leafy.retrieval import search
        with torch.inference_mode():
            pixels = self.processor(images=[image], return_tensors="pt").pixel_values
            vector = self.clip(pixel_values=pixels).image_embeds.float().numpy()
        faiss.normalize_L2(vector)
        return search(self.index, self.training, vector, 5)[0]

    def analyze(self, image):
        import torch
        from torchvision.transforms.functional import normalize, to_tensor
        first, maps = {}, {}
        for m, parts in self.models.items():
            first[m], maps[m] = cnn_prediction(*parts, image)
        hits = self.neighbors(image)
        query = dict(path="input", split="inference", neighbors=hits)
        case = evidence(query, {m: {"input": p} for m, p in first.items()}, self.profiles)
        if case["revisit"]:
            for m, (model, transform, head) in self.models.items():
                size = transform.crop_size[0]
                padded = ImageOps.pad(image, (size, size), color=(124,116,104))
                x = normalize(to_tensor(padded), transform.mean, transform.std)
                with torch.inference_mode():
                    features = model(torch.stack([x, x.flip(-1)])).double()
                    scaled = (features - head["mean"]) / head["scale"]
                    scores = (scaled @ head["coef"].T + head["intercept"]).softmax(1)
                case[m + "_views"] = [dict(zip(head["labels"], v)) for v in scores.tolist()]
        assess(case, self.profiles, self.settings["primary"])
        d = decide(case, self.settings["risk_threshold"])
        return dict(models=first, decision=d, explanation=explain(case, d), neighbors=hits,
                    evidence=case, primary=self.settings["primary"],
                    risk_threshold=self.settings["risk_threshold"]), maps


def cloud_opinions(image):
    """Explicit, separate first-pass comparison. No experiment cache writes."""
    from leafy import agents
    from dotenv import dotenv_values
    keys = dotenv_values(".env", interpolate=False, encoding="utf-8-sig")
    picture = image.copy()
    picture.thumbnail((512,512), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    picture.save(buf, format="JPEG", quality=92)
    encoded = base64.b64encode(buf.getvalue()).decode()
    results = {}
    for m in agents.CLOUD_AGENTS:
        name = agents.API_KEYS[m]
        key = os.getenv(name) or keys.get(name)
        if not key:
            results[m] = {"error": f"Missing {name}"}
            continue
        try:
            answer = agents.request_answer(m, agents.PROMPT, encoded, api_key=key)
            results[m] = agents.parse_answer(answer)
        except (RuntimeError, ValueError, KeyError, IndexError, TypeError):
            results[m] = {"error": "No usable reply. Check model access, quota and connectivity."}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts/inference"))
    parser.add_argument("--cloud", action="store_true", help="Send a resized image to Gemini and Groq")
    args = parser.parse_args()
    with args.photo.open("rb") as f:
        image = read_image(f.read(MAX_BYTES+1))
    result, maps = Pipeline().analyze(image)
    if args.cloud:
        result["cloud"] = cloud_opinions(image)
    args.out.mkdir(parents=True, exist_ok=True)
    for m, (crop, heat) in maps.items():
        crop.save(args.out / (m + "_crop.png"))
        overlay(crop, heat).save(args.out / (m + "_gradcam.png"))
    (args.out/"analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(result["decision"]["action"], result["decision"]["final"] or "Human review", args.out)


if __name__ == "__main__":
    main()
