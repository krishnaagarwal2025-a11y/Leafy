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

    def test_replay_accounting(self):
        baseline = {r["sha256"]:r for r in records(Path("experiments/v26/predictions.csv"))}
        rows = records(OUT / "predictions.csv")
        self.assertEqual(len(rows), 437)
        self.assertEqual({r["sha256"] for r in rows}, set(baseline))
        self.assertEqual(len(baseline), 437)
        for row in rows:
            old = baseline[row["sha256"]]
            for k in ("v26", "truth", "cohort", "ood"):
                self.assertEqual(row[k], old[k])
            if row["ood"] == "reject":
                self.assertFalse(row["v27"])
            if row["v27"]:
                self.assertIn(row["v27"], (row["v27_convnext_tiny"], row["v27_efficientnet_b3"]))
        metrics = json.loads((OUT / "metrics.json").read_text())
        for key, n in (("supported",412), ("mosaic",25)):
            group = [r for r in rows if (r["truth"] == "apple_mosaic") == (key == "mosaic")]
            self.assertEqual(len(group), n)
            for version, m in metrics[key].items():
                self.assertEqual(m["correct"], sum(r[version] == r["truth"] for r in group))
                self.assertEqual(m["deferred"], sum(not r[version] for r in group))
                self.assertEqual(m["correct"] + m["wrong"] + m["deferred"], n)

    def test_checkpoint_selection(self):
        verified = json.loads((OUT / "gpu_results.json").read_text())
        colab = json.loads((OUT / "colab_history.json").read_text())
        for k in ("convnext_tiny", "efficientnet_b3"):
            self.assertEqual(verified[k]["history"], colab[k]["history"])
            self.assertEqual(verified[k]["epoch"], colab[k]["epoch"])
            self.assertIn(verified[k]["sha256"], (OUT / "README.md").read_text())
