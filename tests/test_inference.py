"""Lightweight tests plus an opt-in test using the actual local weights."""

import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from leafy import agents, inference
from leafy.demo import DEFAULT_CASES


class InferenceTests(unittest.TestCase):
    def test_bad_uploads(self):
        for data in (b"", b"not an image", b"x" * (inference.MAX_BYTES + 1)):
            with self.assertRaises(ValueError):
                inference.read_image(data)
        raw = io.BytesIO()
        Image.new("RGB", (10, 40)).save(raw, "PNG")
        with self.assertRaises(ValueError):
            inference.read_image(raw.getvalue())
        wide = io.BytesIO()
        Image.new("RGB", (1024, 32)).save(wide, "PNG")
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            inference.read_image(wide.getvalue())

    def test_orientation_and_overlay(self):
        raw = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (48, 64), "green").save(raw, "JPEG", exif=exif)
        image = inference.read_image(raw.getvalue())
        self.assertEqual(image.size, (64, 48))
        values = np.ones((48, 64))
        self.assertEqual(inference.overlay(image, values, 0).tobytes(), image.tobytes())
        self.assertNotEqual(inference.overlay(image, values).tobytes(), image.tobytes())

    def test_cloud_comparison_is_separate(self):
        photo = Image.new("RGB", (700, 500))
        answer = {"scores": {k: float(k == "rust") for k in agents.LABELS}, "rationale": "Spots"}
        with patch.dict(os.environ, GEMINI_API_KEY="fake", GROQ_API_KEY="fake"), \
                patch("dotenv.dotenv_values", return_value={}), \
                patch.object(agents, "request_answer", side_effect=[answer, RuntimeError("private")]) as request:
            result = inference.cloud_opinions(photo)
        self.assertEqual(result[agents.GEMINI]["predicted_label"], "rust")
        self.assertIn("error", result[agents.GROQ])
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(request.call_count, 2)
        self.assertEqual(photo.size, (700, 500))

    @patch.dict(os.environ, LEAFY_ENABLE_CLOUD="1")
    @unittest.skipUnless(os.getenv("LEAFY_TEST_MODELS") == "1", "Requires local image and model assets")
    def test_real_streamlit_decisions_and_upload(self):
        from streamlit.testing.v1 import AppTest
        from leafy.demo import _load_csv
        saved = _load_csv(inference.RESULTS / "artifacts/reevaluation/decisions.csv")
        app = AppTest.from_file(str(Path("hosted/streamlit_app.py").resolve()), default_timeout=300).run()
        self.assertFalse(app.exception)
        for i, (_, path) in enumerate(DEFAULT_CASES):
            app.selectbox[0].select_index(i).run()
            app.button[0].click().run()
            self.assertFalse(app.exception or app.error)
            self.assertFalse(app.checkbox)
            result, maps = app.session_state["analysis"]
            for field in ("action", "initial", "final", *inference.MODELS):
                self.assertEqual(result["decision"][field], saved[path][field])
            self.assertEqual(len(result["neighbors"]), 5)
            for crop, heat in maps.values():
                self.assertEqual(heat.shape, crop.size[::-1])
                self.assertTrue(np.isfinite(heat).all())
                self.assertGreater(heat.max(), 0)
            app.slider[0].set_value(0).run()
            self.assertFalse(app.exception)
        app.segmented_control[0].set_value("Upload").run()
        self.assertTrue(app.button[0].disabled)
        self.assertNotIn("analysis", app.session_state)
        app.file_uploader[0].upload("bad.jpg", b"bad", "image/jpeg").run()
        self.assertTrue(app.warning)
        app.file_uploader[0].clear().run()
        sample = (inference.PHOTO_ROOT / DEFAULT_CASES[0][1]).read_bytes()
        app.file_uploader[0].upload("arbitrary.jpg", sample, "image/jpeg").run()
        app.button[0].click().run()
        self.assertFalse(app.exception or app.error)
        result, _ = app.session_state["analysis"]
        self.assertEqual(result["decision"]["action"], "retain")
        self.assertNotIn("arbitrary.jpg", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
