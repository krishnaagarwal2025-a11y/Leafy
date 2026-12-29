import unittest
import numpy as np

from leafy import LABELS
from leafy.v2.calibrate26 import cutoff, fit
from leafy.v2.controller26 import ALT, decide, probabilities
from leafy.v2.tta25 import KEYS


class TestV26(unittest.TestCase):
    def setUp(self):
        self.profile = dict(cutoffs=dict.fromkeys(LABELS,.82),caution=.98,disagreement_floor=.85,
                            trust={k:dict.fromkeys(LABELS,.95) for k in KEYS})
        self.profile["cutoffs"][ALT] = .97

    def evidence(self,label,state="normal"):
        votes = dict.fromkeys(LABELS,0)
        votes[label] = 7
        return dict(state=state,votes=votes,support={l:v/7 for l,v in votes.items()})

    def test_no_external_fitting(self):
        for split in ("train","test","external"):
            with self.assertRaises(ValueError):
                fit([dict(split=split,label="rust")],np.ones((1,2,6)),[{}])
        with self.assertRaises(ValueError):
            probabilities(np.full((2,6),np.nan),dict.fromkeys(KEYS,1.))

    def test_class_limits(self):
        good = [(.94,True)]*50
        self.assertAlmostEqual(cutoff("rust",good),.90)
        self.assertGreater(cutoff(ALT,good),1)
        self.assertGreater(cutoff(ALT,[(.999,True)]*30+[(.98,False)]),.98)
        self.assertGreater(cutoff("rust",good[:5]),1)

    def test_alternaria_needs_confirmation(self):
        p = np.array([[.01,0,0,0,0,.99]]*2)
        self.assertEqual(decide(p,self.evidence(ALT),self.profile)["final"],ALT)
        self.assertEqual(decide(p,self.evidence("rust"),self.profile)["reason"],"unconfirmed_alternaria")

    def test_evidence_can_support_either_model(self):
        p = np.array([[.55,0,.45,0,0,0],[.03,0,.97,0,0,0]])
        for pair in (p,p[::-1]):
            hits = self.evidence("rust")
            self.assertEqual(decide(pair,hits,self.profile)["final"],"rust")
            self.assertFalse(decide(pair,hits,self.profile,recheck=False)["final"])
            self.assertFalse(decide(pair,self.evidence("scab"),self.profile)["final"])
            for state in ("reject","caution"):
                self.assertFalse(decide(pair,self.evidence("rust",state),self.profile)["final"])
        p[0] = [.95,0,.05,0,0,0]
        self.assertEqual(decide(p,hits,self.profile)["reason"],"strong_opposition")

    def test_missing_evidence(self):
        evidence = self.evidence("rust")
        evidence["votes"]["rust"] = 2
        with self.assertRaises(ValueError):
            decide(np.ones((2,6))/6,evidence,self.profile)
