"""V2.8 retrieval with pinned training metadata and validation-only OOD calibration."""
import json

import faiss
import numpy as np

from leafy.cornell import records
from leafy.v2.evidence26 import Evidence, metadata_hash
from leafy.v2.features28 import OUT, ROOT, HASHES, sha
from leafy.v2.ood25 import calibrate, level


class Bank(Evidence):
    def __init__(self, gate=None):
        self.info = json.loads((OUT/"banks.json").read_text())
        rows = records(OUT/"references.csv")
        if metadata_hash(rows) != self.info["references"]:
            raise ValueError("Reference metadata changed")
        self.keys = {r["key"] for r in rows}
        if len(self.keys)!=len(rows):
            raise ValueError("Duplicate reference")
        self.meta = [(r["key"],r["label"]) for r in rows if r["bank"]=="known"]
        self.banks = []
        for name in ("known","negative"):
            path = ROOT/(name+".faiss")
            if sha(path)!=self.info[name]["sha256"]:
                raise ValueError("Index changed")
            index = faiss.read_index(str(path))
            if index.ntotal!=sum(r["bank"]==name for r in rows) or index.d!=512:
                raise ValueError("Index metadata mismatch")
            self.banks.append(index)
        # Calibration queries use only continuous scores until each fold is fitted.
        self.gate = gate if gate is not None else dict(floor=0.,margin=0.,severe_floor=-1.)


def fit_gate(rows,hits):
    values = tuple(np.asarray([h[k] for h in hits]) for k in ("peak","margin"))
    limits = calibrate(rows,values)
    return {k:limits[k] for k in ("floor","margin","severe_floor")}


def apply_gate(hit,gate):
    return dict(hit,state=level(hit["peak"],hit["margin"],gate))


def load():
    profile = json.loads((OUT/"profile.json").read_text())
    bank = Bank(profile["gate"])
    if profile["banks"]!=bank.info or profile["weights"]!=list(HASHES):
        raise ValueError("Calibration is stale")
    return profile,bank
