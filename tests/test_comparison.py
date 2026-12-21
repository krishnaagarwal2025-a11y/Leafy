"""Offline tests with the saved CNN checkpoint and an isolated stand-in for the cloud pair."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from leafy import comparison as comp
from leafy import research
from leafy.reevaluate import risk_cutoff


class ComparisonTests(unittest.TestCase):
    def test_cutoff_ignores_test_risk(self):
        cases = [{"split": "validation", "original_status": "review", "risk": 0.55},
                 {"split": "test", "original_status": "review", "risk": 1.0}]
        self.assertEqual(risk_cutoff(cases), 0.55)

    def test_partial_review_rejected(self):
        with patch.object(comp, "read", return_value={"finished": False}):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                comp.build()

    def test_replay_and_render(self):
        # Reuse real, internally consistent CNN evidence under temporary model names.
        # These fixture-only files are deleted before the workflow can stage anything.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "fixture"
            fixture.mkdir()
            for name in ("metrics.json", "decisions.csv", "evidence.json"):
                content = (comp.ROOT / "reevaluation" / name).read_text()
                for old, new in zip(comp.CNN, comp.NAMES):
                    content = content.replace(old, new)
                (fixture / name).write_text(content)
            read_rows = comp.rows
            data = comp.rows()
            for old, new in zip(comp.CNN, comp.NAMES):
                src = comp.ROOT / "baselines" / old / "six_class/predictions.csv"
                (fixture / (new.replace("/", "-") + ".csv")).write_bytes(src.read_bytes())
                labels = {r["path"]: r["predicted_label"] for r in comp.rows(src)}
                for row in data:
                    row[new] = labels[row["path"]]
            count = sum(c["revisit"] for c in comp.read(fixture / "evidence.json"))
            status = root / "state.json"
            status.write_text(json.dumps({"finished": True, "selected": count,
                                          "completed": dict.fromkeys(comp.NAMES, count)}))
            out = root / "report"
            with patch.object(comp, "PUBLISHED", fixture), patch.object(comp, "REVIEW", status), \
                    patch.object(comp, "OUT", out), patch.object(comp, "rows",
                    side_effect=lambda path=None: data if path is None else read_rows(path)):
                comp.build()
            self.assertEqual(len(list(out.iterdir())), 10)
            for path in out.glob("*.png"):
                with Image.open(path) as image:
                    image.verify()
            with (out / "ablations.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 12)
            self.assertEqual(int(rows[0]["accepted"]), 79)
            self.assertAlmostEqual(float(rows[0]["after"]), 72 / 79)
            self.assertIn("Macro", (out / "README.md").read_text(encoding="utf-8"))
            profiles = comp.read(comp.ROOT / "trust/profiles.json")
            (fixture / "trust.json").write_text(json.dumps(
                {new: profiles[old] for old, new in zip(comp.CNN, comp.NAMES)}))
            scores = {c["path"]: {m: c[m + "_views"][0] for m in comp.NAMES}
                      for c in comp.read(fixture / "evidence.json") if c["revisit"]}
            blind = root / "blind.json"
            blind.write_text(json.dumps({"scores": scores, "selected": count, "finished": True}))
            with patch.object(research, "PUBLISHED", fixture), patch.object(research, "BLIND", blind), \
                    patch.object(research, "REVIEW", status), patch.object(research, "rows",
                    side_effect=lambda path=None: data if path is None else read_rows(path)):
                research.build(out=root / "study")
            with (root / "study/matched.csv").open(newline="") as f:
                matched = [r for r in csv.DictReader(f) if r["leafy_budget"] == "True"]
            self.assertEqual(len(matched), 10)
            self.assertEqual({r["reviewed"] for r in matched}, {"11"})
            self.assertEqual([r["errors"] for r in matched[:4]], ["14", "8", "12", "7"])
            self.assertTrue((root / "study/latency.csv").exists())
