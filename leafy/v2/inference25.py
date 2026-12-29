"""Offline Leafy V2.5. Both replay and single-image analysis use this decision rule."""
import json
import math

import numpy as np
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.v2.quality import softmax_np
from leafy.v2.tta25 import ROOT, KEYS, load_model, classify
from leafy.v2.ood25 import level, load_gate, scores


def predict(logits, temperature):
    if np.shape(logits) != (len(LABELS),) or not np.isfinite(logits).all():
        raise ValueError("Invalid logits")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid model temperature")
    probs = softmax_np(logits, temperature)
    return dict(label=LABELS[probs.argmax()], confidence=float(probs.max()))


def decide(models, peak, margin, profile):
    state = level(peak, margin, profile)
    threshold = profile["caution_confidence" if state == "caution" else "confidence"]
    result = dict(action="defer", final="", ood=state, peak=float(peak),
                  margin=float(margin), threshold=threshold, models=models)
    if state == "reject":
        return dict(result, reason="outside_reference_distribution")
    a,b = [models[k] for k in KEYS]
    for item in (a,b):
        if item["label"] not in LABELS or not 0 <= item["confidence"] <= 1:
            raise ValueError("Invalid prediction")
    if a["label"] != b["label"]:
        return dict(result, reason="disagreement")
    if min(a["confidence"], b["confidence"]) < threshold:
        return dict(result, reason="low_confidence")
    return dict(result, action="retain", final=a["label"], reason="retain")


def encode(image):
    import torch
    from leafy.retrieval import MODEL, REVISION, CLIPImageProcessor, CLIPVisionModelWithProjection
    local = ROOT.parent/"clip"
    source = local if (local/"pytorch_model.bin").exists() else MODEL
    processor = CLIPImageProcessor.from_pretrained(source,revision=REVISION)
    encoder = CLIPVisionModelWithProjection.from_pretrained(source,revision=REVISION).eval()
    with torch.inference_mode():
        vector = encoder(**processor(images=[image],return_tensors="pt")).image_embeds
        return torch.nn.functional.normalize(vector, dim=1).numpy()


def analyze(image):
    import torch
    torch.set_num_threads(2)
    image = ImageOps.exif_transpose(image).convert("RGB")
    profile,banks = load_gate()
    peak,margin = [float(x[0]) for x in scores(encode(image),*banks)]
    models = {}
    if level(peak,margin,profile) != "reject":
        for name in KEYS:
            net,size,temperature = load_model(name)
            view = ImageOps.pad(image,(size,size),color=(124,116,104),method=Image.Resampling.LANCZOS)
            models[name] = predict(classify(net,[view])[0],temperature)
            del net
    return decide(models,peak,margin,profile)


if __name__=="__main__":
    import sys
    with Image.open(sys.argv[1]) as image:
        print(json.dumps(analyze(image),indent=2))
