import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from leafy import cornell
from leafy.prepare import image_fingerprints


class CornellTests(unittest.TestCase):
    def test_published_field_results(self):
        root = cornell.OUT
        if not (root / "metrics.json").exists():
            self.skipTest("Field evaluation has not been published yet")
        audit = cornell.records(root / "audit.csv")
        decisions = cornell.records(root / "decisions.csv")
        metrics = cornell.read(root / "metrics.json")
        eligible = {r["image_id"] + ".jpg": r["label"] for r in audit if r["status"] == "eligible"}
        self.assertEqual(len(audit), 1821)
        self.assertEqual(len(decisions), len(eligible))
        self.assertEqual({r["path"]: r["true_label"] for r in decisions}, eligible)
        train = {r["path"] for r in cornell.read(cornell.BASE / "retrieval/training.json")}
        queries = cornell.read(root / "neighbors.json")
        self.assertEqual({q["path"] for q in queries}, set(eligible))
        for q in queries:
            self.assertEqual(len(q["neighbors"]), 5)
            self.assertTrue(all(h["path"] in train for h in q["neighbors"]))
        for model, scores in metrics["field"].items():
            self.assertEqual(json.loads(json.dumps(cornell.scores(decisions, model))), scores)
        revised = [r for r in decisions if r["action"] == "revise"]
        for field, metric in [("initial", "correct_answers_lost"), ("final", "errors_fixed")]:
            self.assertEqual(sum(r[field] == r["true_label"] for r in revised), metrics["review"][metric])

    def test_pixel_and_hash_compatibility(self):
        image = Image.fromarray(np.random.default_rng(4).integers(256, size=(64, 60, 3), dtype=np.uint8))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jpg"
            image.save(path)
            pixel, hashes = cornell.fingerprint(path.read_bytes())
            self.assertEqual(image_fingerprints(path), (pixel, hashes[0]))
            with Image.open(path) as source:
                buffer = io.BytesIO()
                source.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(buffer, format="PNG")
            self.assertIn(cornell.fingerprint(buffer.getvalue())[1][0], hashes)

    def test_outside_predictions_and_deferral(self):
        rows = [{"true_label": "rust", "final": "black_rot"},
                {"true_label": "healthy", "final": "healthy"},
                {"true_label": "scab", "final": ""}]
        scores = cornell.scores(rows, "final")
        self.assertEqual(scores["accuracy"], 0.5)
        self.assertEqual(scores["outside_shared"], 1)
        self.assertEqual(scores["coverage"], 2/3)
        self.assertEqual(sum(map(sum, scores["confusion_matrix"])), 2)

    def test_frozen_heads(self):
        for model in cornell.MODELS:
            head = dict(np.load(cornell.FROZEN / (model + ".npz"), allow_pickle=False))
            self.assertEqual(set(head["labels"]), set(cornell.LABELS))
            probs = cornell.probabilities(head, head["mean"][None])
            self.assertEqual(probs.shape, (1, 6))
            self.assertAlmostEqual(probs.sum(), 1.0)
