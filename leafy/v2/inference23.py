"""Opt-in local pipeline. Existing production entry points continue to run V2."""
import json
from pathlib import Path

from leafy.v2.controller23 import apply
from leafy.v2.features23 import ROOT, OUT, KEYS, sha, weights
from leafy.v2.inference_v2 import V2Pipeline, V2_META_NAMES


def field_preview(path, expected):
    p = Path(path)
    if p.parent not in (ROOT,Path("artifacts/v22")) or p.suffix!=".jpg":
        raise ValueError("Unknown field source")
    if not p.resolve().is_relative_to(p.parent.resolve()) or sha(p)!=expected:
        raise ValueError("Changed field preview")
    return p.read_bytes()


class V23Pipeline(V2Pipeline):
    def __init__(self):
        import faiss
        import torch

        profile = json.loads((OUT/"profile.json").read_text())
        for p,k in [(ROOT/"train.faiss","index_sha256"),(ROOT/"training.json","meta_sha256"),
                    (OUT/"field.csv","field_sha256")]:
            if sha(p)!=profile[k]:
                raise ValueError("Index and calibration mismatch")
        super().__init__(allow_download=False)
        self.profile = profile
        self.index = faiss.read_index(str(ROOT/"train.faiss"))
        self.training = json.loads((ROOT/"training.json").read_text())
        if self.index.ntotal!=len(self.training) or self.index.ntotal!=profile["index_size"]:
            raise ValueError("Index row mismatch")
        self.vectors = self.index.reconstruct_n(0,self.index.ntotal)
        for key in KEYS:
            path = weights(key)
            if sha(path)!=profile["weights"][key]:
                raise ValueError("Recalibrate after changing weights")
            ck = torch.load(path,map_location="cpu",weights_only=True)
            m = self.models[key]
            if tuple(ck["config"]["labels"])!=self.labels or ck["config"]["size"]!=m["size"]:
                raise ValueError("Mismatched class order or image size")
            m["net"].load_state_dict(ck["model"],strict=True)
            m["temperature"] = profile["temperature"][key]
            self.val_trust[V2_META_NAMES[key]] = profile["trust"][key]
            del ck

    def analyze(self,image,*,use_tta=True):
        if not use_tta:
            raise ValueError("V2.3 requires four views")
        result,maps = super().analyze(image,use_tta=True)
        return apply(result,self.profile),maps
