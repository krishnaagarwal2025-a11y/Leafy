import unittest

import numpy as np

from leafy import LABELS
from leafy.v2.controller28 import decide
from leafy.v2.evidence28 import fit_gate
from leafy.v2.tta25 import KEYS


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.profile = dict(cutoffs=dict.fromkeys(LABELS,.85),
                            supported_floor=dict.fromkeys(LABELS,.7),
                            trust={k:dict.fromkeys(LABELS,.9) for k in KEYS},
                            caution=.98,disagreement_floor=.85)

    def hit(self,label,state="normal"):
        votes = dict.fromkeys(LABELS,0)
        votes[label] = 7
        return dict(votes=votes,support={k:v/7 for k,v in votes.items()},state=state)

    def p(self,*pairs):
        p = np.zeros((2,6))
        for i,(label,value) in enumerate(pairs):
            p[i,:] = (1-value)/5
            p[i,LABELS.index(label)] = value
        return p

    def test_supported_recovery(self):
        p = self.p(("healthy",.75),("healthy",.89))
        h = self.hit("healthy")
        self.assertFalse(decide(p,h,self.profile,review=False)["final"])
        self.assertEqual(decide(p,h,self.profile)["final"],"healthy")
        for state in ("caution","reject"):
            self.assertFalse(decide(p,self.hit("healthy",state),self.profile)["final"])

    def test_conflict_and_disabled_class(self):
        p = self.p(("rust",.99),("rust",.95))
        self.assertFalse(decide(p,self.hit("scab"),self.profile)["final"])
        self.profile["cutoffs"]["rust"] = 1.01
        self.assertFalse(decide(p,self.hit("rust"),self.profile)["final"])

    def test_disagreement(self):
        p = self.p(("healthy",.95),("scab",.45))
        self.assertEqual(decide(p,self.hit("healthy"),self.profile)["final"],"healthy")
        self.assertFalse(decide(p,self.hit("rust"),self.profile)["final"])
        self.assertFalse(decide(p,self.hit("healthy","reject"),self.profile)["final"])

    def test_gate_rejects_test_data(self):
        with self.assertRaises(ValueError):
            fit_gate([dict(split="test",label="rust",source="v27")],[dict(peak=.95,margin=.1)])

    def test_frozen_cohorts(self):
        import json
        from pathlib import Path
        from leafy.cornell import records
        from leafy.v2.evidence26 import metadata_hash
        root = Path("experiments/v28")
        refs = records(root/"references.csv")
        val = records(root/"validation_oof.csv")
        uploads = records(root/"predictions.csv")
        profile = json.loads((root/"profile.json").read_text())
        self.assertEqual(metadata_hash(refs),profile["banks"]["references"])
        self.assertEqual(sum(r["bank"]=="known" for r in refs),6869)
        self.assertEqual(len(refs),6941)
        keys = [r["key"] for r in refs+val]+[r["sha256"] for r in uploads]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertEqual(len(val),1165)
        self.assertEqual({r["fold"] for r in val},set("01234"))
        self.assertEqual(len(uploads),437)
        for r in uploads:
            if r["ood"]=="reject":
                self.assertFalse(r["v28"])
            if r["v28"]:
                self.assertIn(r["v28"],(r["primary"],r["secondary"]))
