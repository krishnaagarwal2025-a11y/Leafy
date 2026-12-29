import unittest
import numpy as np
from leafy.cornell import records
from leafy.v2.field24 import OUT, TARGETS
from leafy.v2.ood24 import fit,reject,scores


class TestV24(unittest.TestCase):
    def test_ood_and_replay_are_separate(self):
        replay=records(OUT/"replay.csv")
        known=records(OUT/"field.csv")
        other=records(OUT/"negative/field.csv")
        files={r["file"]:r for r in replay}
        self.assertEqual(len(files),len(replay))
        self.assertTrue(all(r["split"] in ("train","validation") for r in replay))
        self.assertTrue(all(r["sha256"]+".jpg" not in files for r in other))
        self.assertTrue(all(int(r["min_distance"])>6 for r in known+other))
        for r in known:
            row=files[r["sha256"]+".jpg"]
            self.assertEqual((row["split"],row["label"]),(r["split"],r["label"]))
        for label in TARGETS:
            self.assertEqual({r["split"] for r in known if r["label"]==label},{"train","validation"})

    def test_open_set(self):
        profile=fit((np.array([.85,.95]),np.array([.01,.03])))
        self.assertEqual(reject((np.array([.7,.95,.99]),np.array([.1,-.2,.04])),profile).tolist(),
                         [True,True,False])
        with self.assertRaises(ValueError):
            scores(np.zeros((1,512)),None,None)

    def test_source_calibration(self):
        from leafy.v2.source24 import fit_sources
        rows=[dict(source=s,split="validation") for s in ("a","a","b","b")]
        scores=(np.array([.9,.9,.8,.8]),np.array([.01,.01,.03,.03]))
        self.assertEqual(fit_sources(rows,scores),dict(floor=.8,margin=.01))
        rows[1]["split"]="test"
        with self.assertRaises(ValueError):
            fit_sources(rows,scores)
