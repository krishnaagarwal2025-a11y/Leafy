import unittest
from datetime import timedelta
from unittest.mock import patch

from leafy import agents, hosted


class HostedTests(unittest.TestCase):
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
