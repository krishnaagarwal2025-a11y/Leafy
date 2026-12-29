"""Shared V2.5 four-view classifier and resumable offline replay cache."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from leafy import LABELS

ROOT = Path("artifacts/v25")
OUT = Path("experiments/v25")
PARENT = Path("experiments/v24")
KEYS = ("convnext_tiny", "efficientnet_b3")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(name):
    import torch
    from leafy.v2.train import build_backbone
    path = Path("artifacts/v24/gpu") / (name + ".pt")
    info = json.loads((PARENT/"gpu_results.json").read_text())[name]
    if digest(path) != info["sha256"]:
        raise ValueError("V2.4 weights changed")
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = ck["config"]
    if tuple(cfg["labels"]) != LABELS or cfg["run_version"] != "2.4" or cfg["model"] != name:
        raise ValueError("Incompatible model")
    with torch.device("meta"):
        net = build_backbone(name, len(LABELS), pretrained=False)[0]
    net.load_state_dict(ck["model"], assign=True)
    return net.eval(), cfg["size"], ck["temperature"]


def four_views(batch):
    import torch
    size = batch.shape[-1]
    j = max(1, round(.06 * size))
    zoom = torch.nn.functional.interpolate(batch[:,:,j:-j,j:-j], size=(size,size),
                                          mode="bilinear", align_corners=False)
    return torch.cat([batch, batch.flip(-1), zoom, zoom.flip(-1)])


def classify(net, images):
    import torch
    from torchvision import transforms as T
    norm = T.Compose([T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])
    with torch.inference_mode():
        x = four_views(torch.stack([norm(i) for i in images]))
        logits = net(x.contiguous(memory_format=torch.channels_last)).float()
        return logits.reshape(4,len(images),len(LABELS)).mean(0).numpy()


def cache_path(name):
    fingerprint = json.loads((PARENT/"gpu_results.json").read_text())[name]["sha256"]
    return ROOT/name/fingerprint


def cache():
    import torch
    from leafy.v2.views24 import external, view_path
    torch.set_num_threads(3)
    from leafy.v2.audit25 import audit
    photos = list(external()) + list(audit())
    for name in KEYS:
        folder = cache_path(name)
        folder.mkdir(exist_ok=True,parents=True)
        pending = [p for p in photos if not (folder/(p["key"]+".npy")).exists()]
        if not pending:
            continue
        net,size,_ = load_model(name)
        print(name,len(pending),flush=True)
        for i in range(0,len(pending),2):
            batch = pending[i:i+2]
            inputs = [Image.frombytes("RGB",(size,size),view_path(p,size).read_bytes()) for p in batch]
            for p,z in zip(batch,classify(net,inputs)):
                np.save(folder/(p["key"]+".npy"),z)
            if i%50==0:
                print(i,flush=True)
        del net


if __name__=="__main__":
    cache()
