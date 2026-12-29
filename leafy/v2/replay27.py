"""Four-view regression replay on the frozen upload collection."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from leafy import LABELS
from leafy.v2.download27 import ROOT, OUT
from leafy.v2.train import build_backbone
from leafy.v2.tta25 import KEYS, classify, digest
from leafy.v2.views24 import external

HASHES = ("ad1b1ffbb5e278af6ceaceed5f7ac50f899fdf8e4ed06d706c2f846295f0aad0",
          "374e889a240ab44de3be144634d53091ecc9fb394403ece04dd23215fe15cb78")


def folder(i):
    return ROOT / "external" / HASHES[i]


def main():
    torch.set_num_threads(4)
    info = json.loads((OUT / "gpu_results.json").read_text())
    photos = list(external())
    if len(photos) != 437 or len({p["key"] for p in photos}) != 437:
        raise ValueError("Unexpected evaluation set")
    for i, name in enumerate(KEYS):
        path = ROOT / "gpu" / (name + ".pt")
        if digest(path) != HASHES[i] or info[name]["sha256"] != HASHES[i]:
            raise ValueError("Unexpected checkpoint")
        dest = folder(i)
        dest.mkdir(parents=True, exist_ok=True)
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        size = ck["config"]["size"]
        net = build_backbone(name, len(LABELS), pretrained=False)[0]
        net.load_state_dict(ck["model"])
        net.eval()
        pending = [p for p in photos if not (dest / (p["key"] + ".npy")).exists()]
        for start in range(0, len(pending), 4):
            batch = pending[start:start+4]
            views = []
            for p in batch:
                with Image.open(p["path"]) as im:
                    views.append(ImageOps.pad(ImageOps.exif_transpose(im).convert("RGB"),
                                              (size, size), color=(124,116,104),
                                              method=Image.Resampling.LANCZOS))
            for p, z in zip(batch, classify(net, views), strict=True):
                tmp = dest / (p["key"] + ".tmp.npy")
                np.save(tmp, z)
                tmp.replace(dest / (p["key"] + ".npy"))
            if start % 40 == 0:
                print(name, start, flush=True)
        del net, ck


if __name__ == "__main__":
    main()
