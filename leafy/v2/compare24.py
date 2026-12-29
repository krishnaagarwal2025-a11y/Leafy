"""Frozen V2.4 replay. Run both classifiers even on rejects for diagnostic comparisons."""
import json
from pathlib import Path
import faiss
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T
from leafy import LABELS
from leafy.cornell import records, write
from leafy.v2.features23 import KEYS, sha
from leafy.v2.field24 import ROOT, OUT
from leafy.v2.ood24 import Gate, scores, reject, OLD
from leafy.v2.source24 import embeddings
from leafy.v2.views24 import external, view_path
from leafy.v2.train import build_backbone
from leafy.v2.quality import softmax_np


def main():
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(3)
    photos=list(external())
    old={r["sha256"]:r for r in records(OLD/"regression.csv")}
    assert len(photos)==len(old)==437
    assert not {p["key"]+".jpg" for p in photos}.intersection(r["file"] for r in records(OUT/"replay.csv"))
    gate=Gate()
    stats=scores(embeddings(photos),*gate.banks)
    blocked=reject(stats,gate.profile)
    del gate
    result=[]
    for i,photo in enumerate(photos):
        r=photo["record"]
        prior=old[photo["key"]]
        assert (r["file"],r["truth"],r["v22"])==(prior["file"],prior["label"],prior["v22"])
        result.append(dict(file=r["file"],sha256=photo["key"],cohort=prior["cohort"],truth=r["truth"],
                           v2=r["v2"],v21=r["v21"],v22=r["v22"],v23=prior["v23"],
                           peak=float(stats[0][i]),margin=float(stats[1][i]),blocked=int(blocked[i])))
    report=json.loads((OUT/"gpu_results.json").read_text())
    observed=json.loads((OUT/"colab_history.json").read_text())
    transform=T.Compose([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    for name in KEYS:
        path=ROOT/"gpu"/(name+".pt")
        assert sha(path)==report[name]["sha256"]
        assert all(report[name][k]==v for k,v in observed[name].items())
        ck=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        size=ck["config"]["size"]
        with torch.device("meta"):
            net=build_backbone(name,len(LABELS),pretrained=False)[0]
        net.load_state_dict(ck["model"],assign=True)
        net.eval()
        print(name,size,flush=True)
        with torch.inference_mode():
            for start in range(0,len(photos),2):
                batch=[]
                for photo in photos[start:start+2]:
                    data=view_path(photo,size).read_bytes()
                    batch.append(transform(Image.frombytes("RGB",(size,size),data)))
                z=net(torch.stack(batch).contiguous(memory_format=torch.channels_last)).numpy()
                ps=softmax_np(z,ck["temperature"])
                assert np.isfinite(ps).all()
                for row,p in zip(result[start:],ps):
                    row[name]=LABELS[p.argmax()]
                    row[name+"_confidence"]=float(p.max())
                if start%80==0:print(start,flush=True)
        del net,ck
    a,b=KEYS
    for r in result:
        reason=("outside_reference_distribution" if r["blocked"] else "disagreement" if r[a]!=r[b]
                else "low_confidence" if min(r[k+"_confidence"] for k in KEYS)<.9 else "retain")
        r.update(reason=reason,v24=r[a] if reason=="retain" else "")
    write(OUT/"replay_predictions.csv",result)


if __name__=="__main__":
    main()
