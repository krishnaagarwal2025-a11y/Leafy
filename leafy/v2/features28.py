"""Frozen V2.7 models and four-view validation cache."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.cornell import records
from leafy.v2.features23 import photo, sha
from leafy.v2.features26 import validation as previous
from leafy.v2.replay27 import HASHES
from leafy.v2.train import build_backbone
from leafy.v2.tta25 import KEYS, classify

ROOT = Path("artifacts/v28")
OUT = Path("experiments/v28")


def additions():
    return [dict(key=r["sha256"], label=r["label"], source="v27", split=r["split"],
                 path=Path("artifacts/v27")/(r["image_id"]+".jpg"))
            for r in records(Path("experiments/v27/field.csv"))]


def validation():
    rows = previous()+[r for r in additions() if r["split"]=="validation"]
    if len(rows)!=1165 or len({r["key"] for r in rows})!=1165:
        raise ValueError("Unexpected validation cohort")
    return rows


def load_model(i):
    path = Path("artifacts/v27/gpu")/(KEYS[i]+".pt")
    if sha(path)!=HASHES[i]:
        raise ValueError("Unexpected weights")
    ck = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    net = build_backbone(KEYS[i],len(LABELS),pretrained=False)[0]
    net.load_state_dict(ck["model"])
    return net.eval().to(memory_format=torch.channels_last), ck["config"]["size"]


def view(image,size):
    return ImageOps.pad(image,(size,size),color=(124,116,104),method=Image.Resampling.LANCZOS)


def main():
    torch.set_num_threads(3)
    rows = validation()
    for i,name in enumerate(KEYS):
        dest = ROOT/HASHES[i]
        dest.mkdir(parents=True,exist_ok=True)
        net,size = load_model(i)
        pending = [r for r in rows if not (dest/(r["key"]+".npy")).exists()]
        for start in range(0,len(pending),2):
            batch = pending[start:start+2]
            logits = classify(net,[view(photo(r),size) for r in batch])
            for r,z in zip(batch,logits,strict=True):
                tmp = dest/(r["key"]+".tmp.npy")
                np.save(tmp,z)
                tmp.replace(dest/(r["key"]+".npy"))
            if start%100==0:
                print(name,start,len(pending),flush=True)
        del net


if __name__=="__main__":
    main()
