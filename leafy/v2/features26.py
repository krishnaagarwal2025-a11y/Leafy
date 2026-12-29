"""Compute matched validation logits for V2.6 without any external test inputs."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from leafy.v2.tta25 import KEYS, PARENT, load_model, classify, cache_path
from leafy.v2.features23 import cohort, photo
from leafy.v2.ood24 import rows

ROOT = Path("artifacts/v26")
OUT = Path("experiments/v26")


def validation():
    val = [r for r in cohort()+rows(PARENT/"field.csv") if r["split"]=="validation"]
    if len(val)!=1040 or len({r["key"] for r in val})!=1040:
        raise ValueError("Validation split changed")
    return val


def folder(name):
    return ROOT/name/cache_path(name).name


def main(limit=None):
    import torch
    torch.set_num_threads(3)
    val = validation()
    for name in KEYS:
        dest = folder(name)
        dest.mkdir(parents=True,exist_ok=True)
        pending = [r for r in val if not (dest/(r["key"]+".npy")).exists()]
        if not pending:
            continue
        if limit:
            pending = pending[:limit]
        net,size,_ = load_model(name)
        print(name,len(pending),flush=True)
        for i in range(0,len(pending),2):
            batch = pending[i:i+2]
            views = [ImageOps.pad(photo(r),(size,size),color=(124,116,104),
                                  method=Image.Resampling.LANCZOS) for r in batch]
            for r,z in zip(batch,classify(net,views),strict=True):
                tmp = dest/(r["key"]+".tmp.npy")
                np.save(tmp,z)
                tmp.replace(dest/(r["key"]+".npy"))
            if i%100==0:
                print(i,flush=True)
        del net
        if limit:
            break


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, help='Process this many remaining examples for one model')
    main(parser.parse_args().limit)
