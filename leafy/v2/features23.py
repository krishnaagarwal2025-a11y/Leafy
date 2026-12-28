"""Manifest and validation feature preparation for the offline V2.3 candidate."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.cornell import records
from leafy.download import blob_hash
from leafy.v2.field22 import BASE
from leafy.v2.segment import view

ROOT = Path("artifacts/v23")
OUT = Path("experiments/v23")
KEYS = ("convnext_tiny", "efficientnet_b3")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cohort(extension=True):
    result = []
    for r in records(BASE):
        if r["split_v2"] == "validation":
            result.append(dict(key=r["blob_sha"], label=r["label"], source="v2",
                               path=Path("data/v2/raw")/r["path"], split="validation"))
    for version in (["v22", "v23"] if extension else ["v22"]):
        for r in records(Path("experiments")/version/"field.csv"):
            result.append(dict(key=r["sha256"], label=r["label"], source=version,
                               path=Path("artifacts")/version/(r["image_id"]+".jpg"), split=r["split"]))
    if len(set(r["key"] for r in result)) != len(result):
        raise ValueError("Repeated image key")
    return result


def photo(row):
    p = row["path"]
    if (blob_hash(p.read_bytes()) if row["source"]=="v2" else sha(p)) != row["key"]:
        raise ValueError(p)
    with Image.open(p) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def weights(key):
    p = Path("artifacts/v22/cpu")/(key+".pt")
    if sha(p) != json.loads(Path("experiments/v22/cpu_results.json").read_text())[key]["sha256"]:
        raise ValueError("Unexpected V2.2 checkpoint")
    return p


def logits(rows):
    import torch
    from torchvision import transforms as T
    from leafy.v2.train import build_backbone
    torch.set_num_threads(4)
    norm = T.Compose([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    for key in KEYS:
        p = weights(key)
        folder = ROOT/key/sha(p)[:16]
        folder.mkdir(parents=True, exist_ok=True)
        ck = torch.load(p,map_location="cpu",weights_only=True)
        size = ck["config"]["size"]
        assert tuple(ck["config"]["labels"]) == tuple(LABELS)
        net = build_backbone(key,len(LABELS),pretrained=False)[0]
        net.load_state_dict(ck["model"])
        del ck
        net.eval().to(memory_format=torch.channels_last)
        pending = [r for r in rows if r["split"]=="validation" and not (folder/(r["key"]+".npy")).exists()]
        print(key,len(pending),flush=True)
        with torch.inference_mode():
            for i in range(0,len(pending),4):
                batch = pending[i:i+4]
                x = torch.stack([norm(view(photo(r),size,remove=False)[0]) for r in batch])
                j = max(1,round(size*.06))
                z = torch.nn.functional.interpolate(x[:,:,j:-j,j:-j],size=(size,size),mode="bilinear",align_corners=False)
                inputs = torch.cat([x,x.flip(-1),z,z.flip(-1)]).contiguous(memory_format=torch.channels_last)
                scores = net(inputs).reshape(4,len(batch),-1).mean(0).numpy()
                for r,s in zip(batch,scores):
                    np.save(folder/(r["key"]+".npy"),s)
                if i%100==0:
                    print(i,flush=True)
        del net


if __name__ == "__main__":
    import sys
    logits(cohort("--base" not in sys.argv))
