"""Run the V2.4 research candidate on one image after importing Colab results."""
import json
import numpy as np
from PIL import Image, ImageOps
from leafy import LABELS
from leafy.v2.features23 import KEYS, sha
from leafy.v2.field24 import ROOT, OUT
from leafy.v2.ood24 import Gate, scores, reject
from leafy.v2.quality import softmax_np


def analyze(image):
    import torch
    from torchvision import transforms as T
    from leafy.retrieval import MODEL, REVISION, CLIPImageProcessor, CLIPVisionModelWithProjection
    from leafy.v2.train import build_backbone

    image=ImageOps.exif_transpose(image).convert("RGB")
    source="artifacts/clip" if (ROOT.parent/"clip/pytorch_model.bin").exists() else MODEL
    processor=CLIPImageProcessor.from_pretrained(source,revision=REVISION)
    encoder=CLIPVisionModelWithProjection.from_pretrained(source,revision=REVISION).eval()
    with torch.inference_mode():
        vector=encoder(**processor(images=[image],return_tensors="pt")).image_embeds
        q=torch.nn.functional.normalize(vector,dim=1).numpy()
    gate=Gate()
    stats=scores(q,*gate.banks)
    result=dict(action="defer",final="",similarity=float(stats[0][0]),margin=float(stats[1][0]))
    if reject(stats,gate.profile)[0]:
        return dict(result,reason="outside_reference_distribution")
    report=json.loads((OUT/"gpu_results.json").read_text())
    predictions={}
    transform=T.Compose([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    for name in KEYS:
        path=ROOT/"gpu"/(name+".pt")
        if sha(path)!=report[name]["sha256"]:
            raise ValueError("Checkpoint changed")
        ck=torch.load(path,map_location="cpu",weights_only=True)
        cfg=ck["config"]
        if cfg["run_version"]!="2.4" or tuple(cfg["labels"])!=tuple(LABELS):
            raise ValueError("Incompatible checkpoint")
        net=build_backbone(name,len(LABELS),pretrained=False)[0]
        net.load_state_dict(ck["model"])
        net.eval()
        x=transform(ImageOps.pad(image,(cfg["size"],)*2,color=(124,116,104),method=Image.Resampling.LANCZOS))
        with torch.inference_mode():
            p=softmax_np(net(x[None]).numpy(),ck["temperature"])[0]
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite probability")
        predictions[name]=dict(label=LABELS[p.argmax()],confidence=float(p.max()))
    result["models"]=predictions
    if len({p["label"] for p in predictions.values()})!=1:
        return dict(result,reason="disagreement")
    if min(p["confidence"] for p in predictions.values())<.9:
        return dict(result,reason="low_confidence")
    return dict(result,action="retain",final=predictions[KEYS[0]]["label"])


if __name__=="__main__":
    import sys
    with Image.open(sys.argv[1]) as im:
        print(json.dumps(analyze(im),indent=2))
