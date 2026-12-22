import tempfile
import unittest
from pathlib import Path

from leafy import demo


class DemoTests(unittest.TestCase):
    def test_demo_renders_three_cases_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo.md"
            demo.main(["--output", str(out)])
            text = out.read_text(encoding="utf-8")
        self.assertIn("## 1. Agreement", text)
        self.assertIn("## 2. Corrected revision", text)
        self.assertIn("## 3. Deferred human review", text)
        self.assertIn("Retrieved Training Neighbors", text)
        self.assertIn("`revise`", text)
        self.assertIn("`defer`", text)
        self.assertIn("`retain`", text)
        self.assertIn("gemini-helium", text)
        self.assertIn("qwen/qwen3.8-27b", text)


if __name__ == "__main__":
    unittest.main()
