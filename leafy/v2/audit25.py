"""Generate lossless replay inputs for the reclassified held-out reference photos."""
import csv
from PIL import Image, ImageOps
from leafy.v2.tta25 import ROOT, PARENT, digest
from leafy.v2.views24 import CACHE, view_path


def audit():
    with (PARENT/"negative/field.csv").open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"]!="validation":
                continue
            path = ROOT.parent/"v24"/(row["image_id"]+".jpg")
            if digest(path)!=row["sha256"]:
                raise ValueError(path)
            yield dict(key=row["sha256"],path=path,label=row["label"])


if __name__=="__main__":
    CACHE.mkdir(parents=True,exist_ok=True)
    for photo in audit():
        with Image.open(photo["path"]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            for size in (224,300):
                view = ImageOps.pad(rgb,(size,size),color=(124,116,104),method=Image.Resampling.LANCZOS)
                view_path(photo,size).write_bytes(view.tobytes())
