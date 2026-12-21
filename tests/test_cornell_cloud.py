import os
import hashlib
import json
import tempfile
from contextlib import chdir
from pathlib import Path
import unittest
from unittest.mock import patch
from leafy import cornell_cloud as cloud
from leafy import LABELS


class FieldCloudTests(unittest.TestCase):
    def test_matched_publication(self):
        from leafy import agents, cornell
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            cloud.PUBLISHED.mkdir(parents=True)
            cloud.FIELD.mkdir(parents=True)
            cornell.DATA.mkdir(parents=True)
            (cornell.BASE / "reevaluation").mkdir(parents=True)
            queries, audit, cnn, vlm = [], [], [], []
            for i in range(45):
                label = cornell.SHARED[i % 3]
                name = f"cornell_{i:04d}"
                path = name + ".jpg"
                content = name.encode()
                (cornell.DATA/path).write_bytes(content)
                audit.append(dict(image_id=name, sha256=hashlib.sha256(content).hexdigest(),
                                  label=label, status="eligible"))
                queries.append(dict(path=path, split="external", true_label=label,
                                    neighbors=[dict(label="healthy", similarity=.99)] * 5))
                row = dict(path=path, split="test", true_label=label, final="healthy")
                cnn.append({**row, "retrieval": "healthy", **dict.fromkeys(cornell.MODELS, "healthy")})
                vlm.append({**row, **dict.fromkeys(cloud.NAMES, "healthy")})
            cornell.write(cloud.FIELD/"audit.csv", audit)
            cornell.write(cloud.FIELD/"decisions.csv", cnn)
            cornell.write(cornell.BASE/"reevaluation/decisions.csv", cnn)
            cornell.write(cloud.PUBLISHED/"decisions.csv", vlm)
            (cloud.FIELD/"neighbors.json").write_text(json.dumps(queries))
            (cloud.FIELD/"metrics.json").write_text("{}")
            (cloud.PUBLISHED/"metrics.json").write_text(json.dumps(
                {"primary": agents.GEMINI, "risk_threshold": 0.5}))
            (cloud.PUBLISHED/"trust.json").write_text(json.dumps(
                {m: {"healthy": {"trust": .9}} for m in cloud.NAMES}))
            Path("results/research").mkdir()
            Path("results/research/latency.csv").touch()
            with patch.dict(os.environ, GEMINI_API_KEY="a", GROQ_API_KEY="b", GITHUB_OUTPUT="status"), \
                    patch.object(agents, "predict", return_value={"predicted_label": "healthy", "confidence": .9}):
                for _ in range(4):
                    cloud.run()
            self.assertTrue(cloud.load()["finished"])
            metrics = cloud.read(cloud.OUT/"metrics.json")
            self.assertEqual(metrics["matched_internal"]["Cloud controller"]["total"], 45)
            self.assertAlmostEqual(metrics["matched_field"]["Cloud controller"]["accuracy"], 1/3)

    def test_resumes_with_frozen_controller(self):
        models = list(cloud.NAMES)
        state = {"paths": [], "phase": "initial", "retry": {}, "finished": False,
                 "initial": {m: {} for m in models}, "review": {m: {} for m in models}}
        queries = {f"{i}.jpg": {"path": f"{i}.jpg", "split": "external", "true_label": "scab",
                                "neighbors": [{"label": "rust", "similarity": 0.9}] * 5}
                   for i in range(45)}
        profiles = {m: {k: {"trust": .91} for k in LABELS} for m in models}
        calls = set()
        def predict(m, p, prompt):
            if m == models[0] and not state["retry"]:
                raise RuntimeError(m + " quota reached. Retry after 200s.")
            self.assertNotIn((m, p, prompt), calls)
            self.assertNotIn("true_label", prompt)
            calls.add((m, p, prompt))
            return {"predicted_label": "rust", "confidence": .7,
                    "probabilities": {k: float(k == "rust") for k in LABELS}}

        with patch.dict(os.environ, GEMINI_API_KEY="test", GROQ_API_KEY="test"):
            for i in range(10):
                decisions, failed = cloud.process(state, queries, models, predict, profiles,
                                                  {"primary": models[0], "risk_threshold": .51})
                self.assertFalse(failed)
                if i == 0:
                    self.assertIsNotNone(state["retry"][models[0]])
                    self.assertEqual(len(state["initial"][models[1]]), 12)
                if decisions:
                    break
        self.assertTrue(state["finished"])
        self.assertEqual(len(decisions), 45)
        self.assertEqual(len(calls), 180)
        self.assertEqual(cloud.ready(state), [])
        self.assertTrue(all(d["final"] == "rust" for d in decisions))

    def test_waits_for_main_study(self):
        with patch.object(cloud.Path, "exists", return_value=False):
            self.assertEqual(cloud.ready(cloud.load()), [])
