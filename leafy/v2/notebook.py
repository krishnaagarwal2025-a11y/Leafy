"""Build an offline-transferable Colab notebook from explicitly listed public files."""
import json
from pathlib import Path
import base64
import zlib
import uuid

from leafy.v2.expand import OUT

def build():
    cells=[]
    def cell(source,kind="code"):
        item = {"cell_type":kind,"metadata":{},"id":str(uuid.uuid5(uuid.NAMESPACE_URL,source))[:8],
                "source":source.splitlines(True)}
        if kind=="code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)
    cell("""# Leafy V2 · balanced training
Use a free T4 GPU runtime. No Drive mount, credentials or paid resources are required.
The notebook recreates the training modules and pinned public manifest in a temporary directory,
downloads only training and validation photos, and compares masked and original views.
Download the final ZIP before the session ends. Test evaluation stays separate.""","markdown")
    cell("""import torch
if not torch.cuda.is_available():
    raise RuntimeError("Choose a free GPU runtime before running this notebook.")
print(torch.cuda.get_device_name(0), torch.__version__)
import os, tempfile, json, sys, base64, zlib
from pathlib import Path
work = Path(tempfile.mkdtemp(prefix='leafy-'))
os.chdir(work)
sys.path.insert(0, str(work))
print(work)""")
    files = ["__init__","download","cornell","consensus","reevaluate","trust","v2/__init__","v2/data","v2/train","v2/segment"]
    for stem in files:
        path=Path("leafy")/(stem+".py")
        src=path.read_text(encoding="utf-8")
        cell(f"%%writefile {path.as_posix()}\n"+src)
    cells.insert(2,{"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"id":"folders",
                    "source":["Path('leafy/v2').mkdir(parents=True, exist_ok=True)"]})
    encoded=base64.b64encode(zlib.compress((OUT/"manifest.csv").read_bytes(),9)).decode()
    cell("""# Only the public manifest is compressed. The loader verifies its SHA-256.
manifest = Path("experiments/v2/phase2/manifest.csv")
manifest.parent.mkdir(parents=True, exist_ok=True)
manifest.write_bytes(zlib.decompress(base64.b64decode("""+repr(encoded)+""")))
from leafy.v2.train import phase2_rows, run
from leafy.v2.data import collect
rows, digest = phase2_rows()
collect([r for r in rows if r["split"] != "test"])""")
    cell("""from argparse import Namespace
import shutil
import cv2
cv2.setNumThreads(1)
for model in ("resnet18", "efficientnet_b0"):
    for mode in ("masked","original"):
        dest = Path("artifacts/v2") / digest[:12] / model / mode
        if (dest / "complete.json").exists():
            continue
        run(Namespace(model=model, phase2=mode, batch=32, size=224, epochs=8,
                      evaluate=False, predict=None))
        (dest/"complete.json").write_text(json.dumps({"gpu":torch.cuda.get_device_name(0),
            "torch":torch.__version__,"manifest":digest,"model":model,"mode":mode}))
        shutil.make_archive("leafy-v2-results","zip","artifacts/v2")
        torch.cuda.empty_cache()
print("Validation complete. Download leafy-v2-results.zip from Files.")""")
    cell("""from google.colab import files
files.download("leafy-v2-results.zip")""")
    notebook = dict(cells=cells,metadata={"accelerator":"GPU","colab":{"gpuType":"T4"},
                  "kernelspec":{"name":"python3","display_name":"Python 3"}},nbformat=4,nbformat_minor=5)
    (OUT/"Leafy_GPU.ipynb").write_text(json.dumps(notebook,indent=1),encoding="utf-8")

if __name__=="__main__":
    build()
