import json
import unittest
from collections import Counter
from pathlib import Path

from leafy.cornell import records

OUT = Path("experiments/v27")


class Field27Tests(unittest.TestCase):
    def test_expansion(self):
        field = records(OUT / "field.csv")
        audit = json.loads((OUT / "screen.json").read_text())
        self.assertEqual(audit["external"], 437)
        self.assertEqual(len(field), audit["retained"])
        self.assertGreater(min(int(r["min_distance"]) for r in field), 6)
        prior = {r["sha256"] for v in ("v22", "v23", "v24", "v24/negative")
                 for r in records(Path("experiments") / v / "field.csv")}
        self.assertFalse(prior.intersection(r["sha256"] for r in field))
        counts = Counter()
        for r in field:
            self.assertEqual(r["split"], "train" if counts[r["label"]] % 5 else "validation")
            counts[r["label"]] += 1
        self.assertEqual(set(counts), {"healthy", "rust", "scab"})
        self.assertGreaterEqual(min(counts.values()), 25)
        replay = records(OUT / "replay.csv")
        self.assertEqual(len(replay), len({r["file"] for r in replay}))
        self.assertEqual(replay, records(Path("experiments/v24/replay.csv")) + [
            dict(file=r["sha256"] + ".jpg", source="field", label=r["label"], split=r["split"])
            for r in field])
        self.assertEqual({r["split"] for r in replay}, {"train", "validation"})

    def test_notebook(self):
        notebook = json.loads((OUT / "Leafy27.ipynb").read_text())
        for cell in notebook["cells"]:
            compile("".join(cell["source"]), "Leafy27", "exec")
        self.assertIn("version='2.7'", "".join(notebook["cells"][-1]["source"]))
        self.assertIn("leafy27.zip", "".join(notebook["cells"][0]["source"]))
