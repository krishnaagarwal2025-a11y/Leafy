"""Rebuild the V2.4 GPU input archive using the pinned V2.2 replay."""
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from leafy.cornell import records, write
from leafy.v2.features23 import sha
from leafy.v2.field24 import OUT, ROOT
from leafy.v2.notebook22 import build


def pack(version="24"):
    if version == "27":
        from leafy.v2.download27 import ROOT as root, OUT as out
        parent, additions = "24", ("v27",)
    elif version == "24":
        root, out = ROOT, OUT
        parent, additions = "22", ("v23","v24")
    else:
        raise ValueError(version)
    base = Path(f"artifacts/v{parent}/leafy{parent}.zip")
    if sha(base) not in Path(f"experiments/v{parent}/Leafy{parent}.ipynb").read_text():
        raise ValueError("Unexpected parent archive")
    root.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(base) as old, zipfile.ZipFile(root/f"leafy{version}.zip","w") as z:
        rows = json.loads(old.read("rows.json"))
        if rows != records(Path(f"experiments/v{parent}/replay.csv")):
            raise ValueError("Unexpected original replay")
        for r in rows:
            z.writestr(zipfile.ZipInfo(r["file"]),old.read(r["file"]))
        for v in additions:
            for r in records(Path("experiments")/v/"field.csv"):
                path = Path("artifacts")/v/(r["image_id"]+".jpg")
                if sha(path)!=r["sha256"] or r["split"] not in ("train","validation"):
                    raise ValueError(path)
                with Image.open(path) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    img.thumbnail((384,384),Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    img.save(buf,"JPEG",quality=94)
                key = r["sha256"]+".jpg"
                z.writestr(zipfile.ZipInfo(key),buf.getvalue())
                rows.append(dict(file=key,label=r["label"],split=r["split"],source="field"))
        if len({r["file"] for r in rows})!=len(rows):
            raise ValueError("Duplicate replay")
        z.writestr(zipfile.ZipInfo("rows.json"),json.dumps(rows))
    write(out/"replay.csv",rows)
    print(Counter((r["label"],r["split"]) for r in rows))
    build(version)


if __name__=="__main__":
    pack()
