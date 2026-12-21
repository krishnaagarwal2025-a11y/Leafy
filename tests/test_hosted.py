import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from datetime import timedelta
from unittest.mock import patch

from leafy import agents, hosted


class HostedTests(unittest.TestCase):
    def test_paired_resume_and_final_publication(self):
        queries = []
        for split in ("validation", "test"):
            for label in hosted.LABELS:
                for i in range(15):
                    queries.append({"path": str(len(queries)), "split": split, "true_label": label,
                                    "neighbors": [{"label": "rust", "similarity": 0.9}] * 5})
        cache = set()
        blocked = True

        def predict(model, path, context="", *, cache_only=False):
            if context and (model, path) not in cache:
                if cache_only:
                    return None
                if model == agents.GEMINI and blocked:
                    raise RuntimeError(model + " quota reached. Retry after 850s.")
                cache.add((model, path))
            self.assertTrue(context or cache_only)
            scores = {label: float(label == "rust") for label in hosted.LABELS}
            return {"predicted_label": "rust", "probabilities": scores, "rationale": "Test",
                    "confidence": 0.6 if int(path) < 13 else 1.0}

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch("builtins.print"), \
                patch.dict(hosted.os.environ, GEMINI_API_KEY="test", GROQ_API_KEY="test"), \
                patch.object(agents, "read_neighbors", return_value=(queries, {})), \
                patch.object(agents, "predict", side_effect=predict):
            outcomes = {}
            state, metrics = hosted.paired_batch(agents.CLOUD_AGENTS, outcomes)
            self.assertIsNone(metrics)
            self.assertEqual(state["completed"], {agents.GEMINI: 0, agents.GROQ: 12})
            self.assertFalse((hosted.FULL / "metrics.json").exists())
            state, metrics = hosted.paired_batch([agents.GROQ], {})
            self.assertEqual(state["completed"][agents.GROQ], 13)
            blocked = False
            state, metrics = hosted.paired_batch([agents.GEMINI], {})
            self.assertIsNone(metrics)
            state, metrics = hosted.paired_batch([agents.GEMINI], {})
            self.assertTrue(state["finished"])
            self.assertEqual(len(cache), 26)
            hosted.publish_final(queries, state, metrics)
            self.assertEqual(len(hosted.rows(hosted.PUBLISHED / "decisions.csv")), 180)
            self.assertEqual(metrics["validation"]["rechecked"], 13)
            self.assertEqual(metrics["test"]["rechecked"], 0)
            self.assertEqual(set(metrics["first_pass"]), set(agents.CLOUD_AGENTS))
            Path("results/rechecks.json").write_text(json.dumps(state))
            complete = [{m: "rust" for m in hosted.NAMES}]
            self.assertEqual(hosted.plan(complete, {}, hosted.now()), ("done", []))
            self.assertEqual(hosted.research_plan(complete, {}, hosted.now()), ("blind", list(hosted.NAMES)))
            cache.clear()
            blocked = True
            blind = hosted.blind_batch(agents.CLOUD_AGENTS, {})
            self.assertFalse(blind["finished"])
            self.assertEqual(blind["completed"][agents.GROQ], 12)
            hosted.BLIND.write_text(json.dumps(blind))
            blocked = False
            blind = hosted.blind_batch(agents.CLOUD_AGENTS, {})
            hosted.BLIND.write_text(json.dumps(blind))
            blind = hosted.blind_batch([agents.GEMINI], {})
            self.assertTrue(blind["finished"])
            hosted.BLIND.write_text(json.dumps(blind))
            self.assertEqual(hosted.research_plan(complete, {}, hosted.now()), ("done", []))

    def test_prompt_isolation(self):
        case = {agents.GROQ: "rust", "path": "sample", "support": {"scab": 0.99}}
        answer = {"probabilities": {}, "rationale": "test"}
        with patch.object(agents, "predict", return_value=answer) as call:
            agents.recheck([case], (agents.GROQ,))
            guided = call.call_args.args[2]
            agents.recheck([case], (agents.GROQ,), blind=True)
            blind = call.call_args.args[2]
        self.assertIn("scab", guided)
        self.assertEqual(blind, " Re-examine the image. Your initial answer was rust. "
                                "Revise only if visible symptoms support it.")

    def test_independent_deadlines_and_completion(self):
        at = hosted.now()
        data = [{m: "" for m in hosted.NAMES}]
        deadlines = {agents.GEMINI: (at + timedelta(hours=1)).isoformat()}
        self.assertEqual(hosted.due(data, deadlines, at), [agents.GROQ])
        data[0][agents.GROQ] = "rust"
        self.assertEqual(hosted.due(data, deadlines, at), [])
        self.assertEqual(hosted.due(data, deadlines, at + timedelta(hours=1)), [agents.GEMINI])
        data[0][agents.GEMINI] = "scab"
        self.assertEqual(hosted.due(data, {}, at), [])

    def test_quota_persists_precise_retry(self):
        at = hosted.now()
        error = RuntimeError(agents.GROQ + " quota reached. Retry after 850s.")
        with patch.dict(hosted.os.environ, GROQ_API_KEY="test"), patch.object(
            agents, "run", side_effect=error
        ), patch.object(hosted, "now", return_value=at):
            deadline, failed = hosted.attempt(agents.GROQ)
        self.assertFalse(failed)
        self.assertEqual(deadline, (at + timedelta(seconds=852)).isoformat())
