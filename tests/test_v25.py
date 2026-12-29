"""Frozen V2.5 safeguards."""
import unittest
import numpy as np
from leafy.cornell import records
from leafy.v2.ood25 import canonical, route, level, calibrate
from leafy.v2.inference25 import decide
from leafy.v2.tta25 import KEYS, OUT, four_views


class TestV25(unittest.TestCase):
    def test_reference_roles(self):
        self.assertEqual(canonical("frog_eye_leaf_spot"),"black_rot")
        self.assertEqual(canonical("Frogeye leaf spot"),"black_rot")
        rows = records(OUT/"references.csv")
        self.assertEqual(len({r["sha256"] for r in rows}),143)
        for r in rows:
            self.assertEqual(route(r),r["role"])
            if r["role"]=="negative":
                self.assertEqual(r["label"],"complex")
            if r["split"]=="validation":
                self.assertEqual(r["role"],"audit")
        with self.assertRaises(ValueError):
            route(dict(label="complex",split="test"))
        with self.assertRaises(ValueError):
            canonical("unknown")

    def test_thresholds(self):
        val = [dict(label="healthy",split="validation",source=s) for s in ["v2","v2","v24"]]
        scores = (np.array([.96,.96,.86]),np.array([.2,.2,.1]))
        p = calibrate(val,scores)
        self.assertAlmostEqual(p["floor"],.91)
        self.assertEqual(level(.92,.18,p),"normal")
        self.assertEqual(level(.89,.18,p),"caution")
        self.assertEqual(level(.89,.12,p),"reject")
        self.assertEqual(level(.99,-.02,p),"reject")
        self.assertEqual(level(.70,.22,p),"reject")
        with self.assertRaises(ValueError):
            level(np.nan,.1,p)
        for split in ("train","test"):
            val[0]["split"]=split
            with self.assertRaises(ValueError):
                calibrate(val,scores)

    def test_caution_requires_stronger_agreement(self):
        p = dict(floor=.9,severe_floor=.8,margin=.02,confidence=.9,caution_confidence=.98)
        pair = {k:dict(label="black_rot",confidence=.95) for k in KEYS}
        self.assertEqual(decide(pair,.94,.03,p)["final"],"black_rot")
        self.assertEqual(decide(pair,.89,.03,p)["final"],"")
        for m in pair.values():
            m["confidence"]=.99
        self.assertEqual(decide(pair,.89,.03,p)["final"],"black_rot")
        self.assertEqual(decide(pair,.75,.06,p)["final"],"")
        pair[KEYS[1]]["label"]="healthy"
        self.assertEqual(decide(pair,.98,.06,p)["reason"],"disagreement")

    def test_four_views(self):
        import torch
        x = torch.arange(200,dtype=torch.float32).reshape(2,1,10,10)
        a,b,c,d = four_views(x).chunk(4)
        torch.testing.assert_close(a,x)
        torch.testing.assert_close(b,x.flip(-1))
        torch.testing.assert_close(c,torch.nn.functional.interpolate(
            x[:,:,1:-1,1:-1],(10,10),mode="bilinear",align_corners=False))
        torch.testing.assert_close(d,c.flip(-1))
