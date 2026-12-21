import os
import unittest
from unittest.mock import patch
from leafy import cornell_cloud as cloud
from leafy import LABELS


class FieldCloudTests(unittest.TestCase):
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
