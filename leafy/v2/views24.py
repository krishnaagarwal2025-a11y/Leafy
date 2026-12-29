"""Prepare lossless, single-view inputs separately from torch on low-memory hosts."""
import csv
import hashlib
from pathlib import Path
from PIL import Image, ImageOps

CACHE=Path("artifacts/v24/views")

def external():
    with Path("../output/Leafy22-predictions.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            file=r["file"]
            folder=dict(p="live-check",l="field30",f="compare21",g="compare22")[file[0]]
            path=Path("artifacts")/folder/file
            if hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
                raise ValueError(path)
            yield dict(key=r["sha256"],path=path,record=r)

def view_path(photo,size):
    return CACHE/(photo["key"]+f"-{size}.rgb")

if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    for i,photo in enumerate(external()):
        with Image.open(photo["path"]) as image:
            ImageOps.exif_transpose(image,in_place=True)
            rgb=image.convert("RGB")
            for size in (224,300):
                x=ImageOps.pad(rgb,(size,size),color=(124,116,104),method=Image.Resampling.LANCZOS)
                view_path(photo,size).write_bytes(x.tobytes())
            rgb.close()
        if i%100==0:print(i,flush=True)
