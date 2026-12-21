"""Offline regression checks for provider isolation and evidence handling."""

import io
import json
import os
import tempfile
import unittest
from urllib.error import HTTPError
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from leafy import LABELS, agents


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.answer = {
            "scores": {label: int(label == "rust") for label in LABELS},
            "rationale": "Orange spots.",
        }

    def test_invalid_scores(self):
        for value in (float("nan"), -1, True, 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                agents.parse_answer({**self.answer, "scores": {**self.answer["scores"], "scab": value}})

    def test_cache_isolates_agents_and_rechecks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            filename = "secret_ground_truth.jpg"
            Image.new("RGB", (32, 32)).save(root / filename)
            with patch.object(agents, "ROOT", root), patch.object(agents, "OUTPUT", root), \
                    patch.object(agents, "request_answer", return_value=self.answer) as request:
                for model in agents.AGENTS:
                    self.assertIsNone(agents.predict(model, filename, cache_only=True))
                    agents.predict(model, filename)
                    self.assertEqual(agents.predict(model, filename, cache_only=True)["predicted_label"], "rust")
                    agents.predict(model, filename)
                    agents.predict(model, filename, " Recheck with retrieval")
                self.assertEqual(request.call_count, 4)
                for call in request.call_args_list:
                    self.assertNotIn(filename, call.args[1])

    def test_auth_only_goes_to_openai(self):
        message = {"content": json.dumps(self.answer)}
        responses = [
            io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode()),
            io.BytesIO(json.dumps({"message": message}).encode()),
        ]
        with patch.dict(os.environ, OPENAI_API_KEY="test"), \
                patch.object(agents, "urlopen", side_effect=responses) as send:
            for model in agents.AGENTS:
                self.assertEqual(agents.request_answer(model, "prompt", "image"), self.answer)
            remote, local = [call.args[0] for call in send.call_args_list]
            self.assertEqual(remote.host, "api.openai.com")
            self.assertEqual(remote.get_header("Authorization"), "Bearer test")
            self.assertEqual(local.host, "127.0.0.1:11434")
            self.assertIsNone(local.get_header("Authorization"))

    def test_cloud_pair_end_to_end_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            queries = []
            for split, color in (("validation", "green"), ("test", "red")):
                path = split + ".jpg"
                Image.new("RGB", (32, 32), color).save(root / path)
                queries.append({"path": path, "split": split, "true_label": "rust",
                                "neighbors": [{"label": "rust", "similarity": 0.95}] * 5})

            def response(request, timeout):
                payload = json.loads(request.data)
                self.assertIn(payload["model"], agents.CLOUD_AGENTS)
                if payload["model"] == agents.GEMINI:
                    self.assertEqual(request.host, "generativelanguage.googleapis.com")
                    self.assertEqual(request.get_header("X-goog-api-key"), "gemini-test")
                    self.assertIsNone(request.get_header("Authorization"))
                    self.assertFalse(payload["store"])
                    self.assertEqual(payload["response_format"]["schema"], agents.SCHEMA)
                    self.assertEqual(payload["input"][1]["mime_type"], "image/jpeg")
                    prompt = payload["input"][0]["text"]
                    winner = "healthy"
                else:
                    self.assertEqual(request.host, "api.groq.com")
                    self.assertEqual(request.get_header("Authorization"), "Bearer groq-test")
                    self.assertIsNone(request.get_header("X-goog-api-key"))
                    self.assertEqual(payload["response_format"]["json_schema"]["schema"], agents.SCHEMA)
                    self.assertTrue(payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
                    prompt = payload["messages"][0]["content"][0]["text"]
                    winner = "rust"
                self.assertNotIn(".jpg", prompt)
                self.assertNotIn("true_label", prompt)
                if "Re-examine" in prompt:
                    winner = "rust"
                answer = json.dumps({"scores": {label: int(label == winner) for label in LABELS},
                                     "rationale": "Visible symptoms."})
                if payload["model"] == agents.GEMINI:
                    data = {"status": "completed", "steps": [
                        {"type": "model_output", "content": [{"type": "text", "text": answer}]}]}
                else:
                    data = {"choices": [{"message": {"content": answer}}]}
                return io.BytesIO(json.dumps(data).encode())

            with patch.dict(os.environ, GEMINI_API_KEY="gemini-test", GROQ_API_KEY="groq-test"), \
                    patch.object(agents, "ROOT", root), patch.object(agents, "OUTPUT", root), \
                    patch.object(agents, "read_neighbors", return_value=(queries, {})), \
                    patch.object(agents, "urlopen", side_effect=response) as send, \
                    patch("builtins.print"):
                agents.run(agents.CLOUD_AGENTS, True)
                self.assertEqual(send.call_count, 8)
                agents.run(agents.CLOUD_AGENTS, True)
                self.assertEqual(send.call_count, 8)
                output = root / "cloud" / "full"
                self.assertTrue((output / "qwen-qwen3.8-27b.csv").exists())
                trust = json.loads((output / "trust.json").read_text())
                metrics = json.loads((output / "metrics.json").read_text())
                self.assertEqual(set(trust), set(agents.CLOUD_AGENTS))
                self.assertEqual(metrics["primary"], agents.GROQ)
                self.assertEqual(metrics["test"]["rechecked"], 1)

    def test_gemini_temporary_overload(self):
        error = HTTPError("https://generativelanguage.googleapis.com", 503, "busy", {}, io.BytesIO())
        answer = io.BytesIO(json.dumps({"status": "completed", "steps": [
            {"type": "model_output", "content": [{"type": "text", "text": json.dumps(self.answer)}]}
        ]}).encode())
        with patch.dict(os.environ, GEMINI_API_KEY="test"), \
                patch.object(agents, "urlopen", side_effect=[error, answer]), \
                patch.object(agents.time, "sleep") as wait, patch("builtins.print"):
            self.assertEqual(agents.request_answer(agents.GEMINI, "prompt", "image"), self.answer)
            wait.assert_called_once_with(10)

    def test_cloud_short_rate_limit_retries(self):
        error = HTTPError("https://api.groq.com", 429, "rate limit",
                          {"Retry-After": "2"}, io.BytesIO())
        answer = io.BytesIO(json.dumps({"choices": [{"message": {
            "content": json.dumps(self.answer)}}]}).encode())
        with patch.dict(os.environ, GROQ_API_KEY="test"), \
                patch.object(agents, "urlopen", side_effect=[error, answer]) as send, \
                patch.object(agents.time, "sleep") as wait, patch("builtins.print"):
            self.assertEqual(agents.request_answer(agents.GROQ, "prompt", "image"), self.answer)
            wait.assert_called_once_with(3)
            self.assertEqual(send.call_count, 2)

    def test_daily_rate_limit_reports_resume(self):
        error = HTTPError("https://api.groq.com", 429, "rate limit",
                          {"Retry-After": "7200"}, io.BytesIO())
        with patch.dict(os.environ, GROQ_API_KEY="test"), \
                patch.object(agents, "urlopen", side_effect=error) as send, \
                patch.object(agents.time, "sleep") as wait:
            with self.assertRaisesRegex(RuntimeError, "resume from cache"):
                agents.request_answer(agents.GROQ, "prompt", "image")
            wait.assert_not_called()
            self.assertEqual(send.call_count, 1)
