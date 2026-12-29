"""Single-image analysis for the isolated V2.8 research candidate."""
import json
import sys

import torch
from PIL import Image, ImageOps

from leafy.v2.controller26 import probabilities
from leafy.v2.controller28 import decide
from leafy.v2.evidence28 import load
from leafy.v2.features28 import load_model, view
from leafy.v2.clip28 import encoder
from leafy.v2.tta25 import KEYS, classify


def analyze(image):
    torch.set_num_threads(2)
    profile,bank = load()
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    hit = bank.query(encoder()(rgb))[0]
    if hit["state"]=="reject":
        return dict(final="",action="defer",reason="outside_reference_distribution",
                    rechecked=False,evidence=hit)
    logits = []
    for i in range(len(KEYS)):
        net,size = load_model(i)
        logits.append(classify(net,[view(rgb,size)])[0])
        del net
    p = probabilities(logits,profile["temperatures"])
    return dict(decide(p,hit,profile),evidence=hit,
                confidence={k:float(x.max()) for k,x in zip(KEYS,p)})


if __name__=="__main__":
    with Image.open(sys.argv[1]) as im:
        print(json.dumps(analyze(im),indent=2))
