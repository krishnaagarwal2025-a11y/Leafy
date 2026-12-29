"""Verify an imported Colab run, or smoke-test both networks without publishing weights."""
import argparse
import json
import zipfile
import torch

from leafy.v2.field24 import ROOT, OUT
from leafy.v2.features23 import KEYS, sha
from leafy.v2.release import resolve_asset
from leafy.v2.tune22 import tune
from leafy.v2.verify22 import verify


def main(root=ROOT, out=OUT, version="2.4"):
    tag = version.replace(".", "")
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--results")
    args=parser.parse_args()
    torch.set_num_threads(2)
    bundle=root/f"leafy{tag}.zip"
    inputs=root/"inputs"
    folder=root/"gpu"
    if sha(bundle) not in (out/f"Leafy{tag}.ipynb").read_text():
        raise ValueError("Wrong training archive")
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(inputs)
    if args.smoke:
        for name in KEYS:
            tune(name,resolve_asset(name),inputs,root,sha(bundle),smoke=True,version=version)
        return
    with zipfile.ZipFile(args.results) as archive:
        required=[name+"."+suffix for name in KEYS for suffix in ("pt","json","npz")]
        if archive.read("rows.json")!=(inputs/"rows.json").read_bytes():
            raise ValueError("Replay mismatch")
        if not set(required)<=set(archive.namelist()):
            raise ValueError("Missing results")
        folder.mkdir(exist_ok=False)
        archive.extractall(folder,members=required)
    report=verify(folder,inputs,out,bundle,version)
    (out/"gpu_results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
