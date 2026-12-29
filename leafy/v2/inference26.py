"""Local V2.6 diagnosis with auditable training neighbors."""
import json
from PIL import Image, ImageOps

from leafy.v2.tta25 import KEYS, classify, load_model
from leafy.v2.controller26 import decide, probabilities
from leafy.v2.evidence26 import Evidence, metadata_hash
from leafy.v2.features26 import OUT
from leafy.v2.inference25 import encode


def load():
    profile = json.loads((OUT/"profile.json").read_text())
    engine = Evidence()
    if (profile["gate_sha256"]!=metadata_hash(engine.gate)
            or profile["metadata_sha256"]!=metadata_hash(engine.meta)
            or profile["weights"]!=engine.gate["weights"]):
        raise ValueError("Reference or model drift. Recalibrate before use.")
    return profile,engine


def analyze(image):
    import torch
    torch.set_num_threads(2)
    profile,engine = load()
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    evidence = engine.query(encode(rgb))[0]
    if evidence["state"]=="reject":
        return dict(action="defer",reason="outside_reference_distribution",final="",
                    rechecked=False,evidence=evidence)
    logits = []
    for k in KEYS:
        net,size,_ = load_model(k)
        view = ImageOps.pad(rgb,(size,size),color=(124,116,104),method=Image.Resampling.LANCZOS)
        logits.append(classify(net,[view])[0])
        del net
    p = probabilities(logits,profile["temperatures"])
    decision = decide(p,evidence,profile)
    return dict(decision,evidence=evidence,confidence={k:float(x.max()) for k,x in zip(KEYS,p)})


if __name__=="__main__":
    import sys
    with Image.open(sys.argv[1]) as im:
        print(json.dumps(analyze(im),indent=2))
