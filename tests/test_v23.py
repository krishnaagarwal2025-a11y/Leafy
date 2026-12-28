"""Regression checks for the local V2.3 candidate."""
import unittest

import numpy as np

from leafy import LABELS
from leafy.v2.calibrate23 import prepare,select
from leafy.v2.controller23 import assess,decide
from leafy.v2.features23 import KEYS, OUT
from leafy.v2.index23 import build_index
from leafy.v2.restore23 import manifest
from leafy.cornell import records


class TestV23(unittest.TestCase):
    def test_no_test_or_duplicate_neighbors(self):
        row = dict(blob_sha="a",split_v2="train")
        x = np.eye(1,512,dtype=np.float32)
        self.assertEqual(build_index([row],x,set()).ntotal,1)
        with self.assertRaises(ValueError):
            build_index([row],x,{"a"})
        with self.assertRaises(ValueError):
            build_index([row,row],np.vstack([x,x]),set())
        for split in ("validation","test"):
            with self.assertRaises(ValueError):
                build_index([dict(row,split_v2=split)],x,set())
            with self.assertRaises(ValueError):
                prepare([dict(split=split if split=="test" else "train")],x,{})

    def test_manifest(self):
        rows = manifest()
        self.assertEqual(rows,records(OUT/"manifest.csv"))
        self.assertTrue(all(r["split"] in ("train","validation") for r in rows))
        for label in ("scab","rust","alternaria_leaf_spot"):
            added = [r for r in rows if r["source"]=="v23" and r["label"]==label]
            self.assertEqual({r["split"] for r in added},{"train","validation"})
        self.assertTrue(all(int(r["min_distance"])>6 for r in records(OUT/"field.csv")))

    def test_class_cutoff_and_no_revisions(self):
        a = dict(first="healthy",gate="score",risk=.019)
        b = dict(first="rust",gate="score",risk=.044)
        cutoffs = select([(a,"healthy"),(b,"rust"),(dict(b,risk=.05),"healthy")])
        self.assertEqual((cutoffs["healthy"],cutoffs["rust"]),(.02,.05))
        self.assertEqual(cutoffs["scab"],0.)
        self.assertEqual(decide(dict(a,risk=.02),dict(cutoffs=cutoffs))[0],"")
        for gate in ("insufficient_evidence","strong_neighbor_conflict","model_disagreement"):
            self.assertFalse(decide(dict(a,gate=gate),dict(cutoffs=cutoffs))[0])

    def test_paired_ood(self):
        thresholds = dict(clip_sim_threshold=.9,clip_sim_median=.96,msp_threshold=.8,energy_threshold=-3.)
        profile = dict(temperature=dict.fromkeys(KEYS,1.),
            ood={k:dict.fromkeys(LABELS,thresholds) for k in KEYS},
            trust={k:{l:dict(trust=.95) for l in LABELS} for k in KEYS})
        hits = [dict(blob_sha=str(i),similarity=.86,label="healthy") for i in range(5)]
        z = np.zeros((2,6))
        self.assertEqual(assess(z,hits,profile)["gate"],"insufficient_evidence")
        z[:,0]=9
        self.assertEqual(assess(z,hits,profile)["gate"],"score")
        z[1,1]=12
        self.assertEqual(assess(z,hits,profile)["gate"],"model_disagreement")
        with self.assertRaises(ValueError):
            assess(z,[],profile)
        with self.assertRaises(ValueError):
            assess(z*np.nan,hits,profile)
