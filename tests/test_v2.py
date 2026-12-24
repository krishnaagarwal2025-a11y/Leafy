"""Regression checks for the separate V2 dataset and training split."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from leafy.cornell import records
from leafy.v2.data import close_match, screen
from leafy.v2.train import checked_rows

HAS_CV2 = importlib.util.find_spec("cv2") is not None


def sample(n, label="rust", variants=None):
    return {
        "path": f"{label}/{n}.jpg",
        "pixel_sha": str(n),
        "label": label,
        "variants": variants or [n],
        "dhash": f"{n:016x}",
    }


class V2Tests(unittest.TestCase):
    def test_screen_and_preserve(self):
        base = [{"dhash": "0", "pixel_sha": "0", "split": "test"}]
        rows = [
            sample(15),
            sample(65535, variants=[65535, 0xFF0000]),
            sample(0xFFFF00000000),
            sample(0xFFFF00000001),
        ]
        expanded, excluded = screen(base, rows, [0xFF0000])
        self.assertEqual(expanded[:1], base)
        self.assertEqual(len(expanded), 2)
        self.assertEqual(expanded[1]["split"], "train")
        self.assertEqual(
            [x["reason"] for x in excluded],
            ["v1_overlap", "cornell_overlap", "duplicate"],
        )
        self.assertFalse(close_match([31], [0]))

    def test_conflicting_labels_remove_both(self):
        expanded, excluded = screen([], [sample(31), sample(31, "healthy")], [])
        self.assertFalse(expanded)
        self.assertEqual(len(excluded), 2)

    def test_refuse_changed_split(self):
        base = records(Path("results/data/processed/manifest.csv"))
        for change in ("test", "validation"):
            with (
                patch(
                    "leafy.v2.train.records",
                    side_effect=[base, base + [dict(sample(42), split=change)]],
                ),
                self.assertRaisesRegex(ValueError, "training additions"),
            ):
                checked_rows()

    def test_published_manifest(self):
        from collections import Counter

        from leafy.v2.data import field_hashes

        base = records(Path("results/data/processed/manifest.csv"))
        rows = records(Path("experiments/v2/manifest.csv"))
        self.assertEqual(rows[: len(base)], base)
        self.assertEqual(len(rows), len({r["pixel_sha"] for r in rows}))
        self.assertEqual(
            Counter(r["split"] for r in rows),
            {"train": 1532, "validation": 90, "test": 90},
        )
        self.assertEqual(len(field_hashes()), 1821)
        self.assertTrue(all(r["split"] == "train" for r in rows[len(base) :]))

    def test_screen_fast_matches_screen(self):
        import numpy as np
        from leafy.v2.expand_al9 import screen_fast

        base = [{"dhash": "0", "pixel_sha": "0", "split": "test", "label": "healthy", "path": "healthy/0.jpg", "repo": "r"}]
        rows_a = [
            sample(15),
            sample(65535, variants=[65535, 0xFF0000]),
            sample(0xFFFF00000000),
            sample(0xFFFF00000001),
            sample(0xABCDEF012345, "scab"),
        ]
        rows_b = [dict(r, variants=list(r["variants"]), repo="r") for r in rows_a]
        rows_a = [dict(r, variants=list(r["variants"]), repo="r") for r in rows_a]
        kept_slow, excl_slow = screen(base, rows_a, [0xFF0000])
        kept_fast, excl_fast = screen_fast(base, rows_b, [0xFF0000])
        self.assertEqual([r["path"] for r in kept_fast], [r["path"] for r in kept_slow])
        self.assertEqual([x["reason"] for x in excl_fast], [x["reason"] for x in excl_slow])

    @unittest.skipUnless(HAS_CV2, "Requires opencv-python-headless")
    def test_adaptive_segment_preserves_powdery_and_studio(self):
        import numpy as np
        from PIL import Image, ImageDraw
        from leafy.v2.segment import isolate_with_meta

        # Synthetic uniform gray studio image with a pale powdery-mildew leaf in the center.
        img = Image.new("RGB", (224, 224), (165, 165, 162))
        draw = ImageDraw.Draw(img)
        draw.ellipse([55, 35, 169, 189], fill=(235, 238, 228))  # mostly white powdery leaf!
        draw.ellipse([80, 90, 145, 155], fill=(90, 130, 65))     # partial green tissue
        res, alpha, meta = isolate_with_meta(img, mode="adaptive")
        self.assertTrue(meta["applied"])
        self.assertEqual(meta["strategy"], "studio_lab")
        self.assertIsNotNone(alpha)
        # Center powdery pixel must be retained!
        alpha_np = np.asarray(alpha)
        self.assertGreater(alpha_np[70, 112], 200)
        self.assertLess(alpha_np[5, 5], 50)
        self.assertEqual(res.size, img.size)

    @unittest.skipUnless(HAS_CV2, "Requires opencv-python-headless")
    def test_quality_tta_calibration_and_ood(self):
        import numpy as np
        from PIL import Image
        from leafy.v2.quality import (
            assess_image_quality,
            calibrate_ood_thresholds,
            check_ood,
            ece_score,
            fit_temperature,
            nll_score,
            softmax_np,
            tta_views,
        )

        # Quality assessment detects dark low-res blur.
        dark = Image.new("RGB", (80, 80), (10, 10, 10))
        q = assess_image_quality(dark)
        self.assertFalse(q["ok"])
        self.assertGreaterEqual(len(q["warnings"]), 2)

        # TTA returns 4 aspect-preserving square views.
        rect = Image.new("RGB", (320, 200), (60, 120, 50))
        views = tta_views(rect, 224)
        self.assertEqual(len(views), 4)
        self.assertTrue(all(v.size == (224, 224) for v in views))

        # Temperature scaling strictly lowers NLL and ECE on overconfident logits.
        rng = np.random.default_rng(7)
        targets = rng.integers(0, 6, size=300)
        raw = rng.normal(0.0, 1.0, size=(300, 6))
        raw[np.arange(300), targets] += 1.6  # realistic partial separability
        logits = raw * 3.5  # artificially overconfident
        t = fit_temperature(logits, targets)
        self.assertGreater(t, 1.5)
        self.assertLess(nll_score(logits, targets, t), nll_score(logits, targets, 1.0))
        ece_raw, _ = ece_score(softmax_np(logits, 1.0), targets)
        ece_cal, _ = ece_score(softmax_np(logits, t), targets)
        self.assertLess(ece_cal, ece_raw)

        # OOD check catches low similarity.
        th = calibrate_ood_thresholds(np.linspace(0.75, 0.95, 50))
        self.assertTrue(check_ood(0.45, thresholds=th)["is_ood"])
        self.assertFalse(check_ood(0.90, thresholds=th)["is_ood"])

    def test_consensus_v2_risk_catches_low_support_agreement(self):
        import numpy as np
        from leafy import LABELS
        from leafy.v2.research_v2 import detect_consensus_v2

        trust = {l: {"correct": 8, "predicted": 10, "trust": 0.75} for l in LABELS}
        # Both models predict healthy moderately, but neighbors strongly suggest scab.
        pa = np.array([0.48, 0.05, 0.05, 0.35, 0.04, 0.03])
        pb = np.array([0.45, 0.05, 0.05, 0.38, 0.04, 0.03])
        neighbors = [
            {"label": "scab", "similarity": 0.92},
            {"label": "scab", "similarity": 0.90},
            {"label": "healthy", "similarity": 0.80},
            {"label": "scab", "similarity": 0.88},
            {"label": "healthy", "similarity": 0.78},
        ]
        det = detect_consensus_v2(pa, pb, neighbors, LABELS, trust, trust)
        self.assertTrue(det["agreement"])
        self.assertEqual(det["original_status"], "review")
        self.assertGreater(det["risk_score"], 0.65)
        self.assertIn("low_retrieval_support", det["flag_reasons"])
        self.assertIn("high_entropy", det["flag_reasons"])

    def test_release_manifest_and_checksum_helpers(self):
        import tempfile
        from leafy.v2.release import (
            MANIFEST_PATH,
            load_release_manifest,
            resolve_asset,
            sha256_file,
            verify_checksum,
        )

        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "pair_metrics_v2.json"
            fp.write_bytes(b"leafy-v2-test-payload")
            digest = sha256_file(fp)
            self.assertTrue(verify_checksum(fp, digest))
            self.assertFalse(verify_checksum(fp, "0" * 64))
            fake_manifest = {
                "assets": {
                    "pair_metrics": {
                        "filename": "pair_metrics_v2.json",
                        "sha256": digest,
                        "url": "https://example.invalid/pair_metrics_v2.json",
                    }
                }
            }
            resolved = resolve_asset(
                "pair_metrics", manifest=fake_manifest, cache_dir=Path(tmp), allow_download=False
            )
            self.assertEqual(resolved, fp)

        if MANIFEST_PATH.is_file():
            m = load_release_manifest(MANIFEST_PATH)
            self.assertEqual(m["tag"], "v2.0-kaggle-t4")
            self.assertGreaterEqual(len(m["assets"]), 7)
            for info in m["assets"].values():
                self.assertEqual(len(info["sha256"]), 64)

    def test_ood_and_matched_coverage_helpers(self):
        import numpy as np
        from leafy.v2.final_analyses import (
            compute_matched_coverage_metrics,
            compute_ood_metrics,
            free_energy,
            generate_synthetic_ood_images,
        )

        synth = generate_synthetic_ood_images(size=224, seed=1)
        self.assertEqual(len(synth), 48)
        self.assertTrue(all(im.size == (224, 224) for _, _, im in synth))

        id_logits = np.array([[6.0, 0.0, 0.0], [5.5, 0.1, 0.0]])
        ood_logits = np.array([[0.2, 0.1, 0.0], [0.0, 0.2, 0.1]])
        self.assertLess(free_energy(id_logits).mean(), free_energy(ood_logits).mean())

        ood_res = compute_ood_metrics(np.array([0.1, 0.2, 0.15, 0.25]), np.array([0.8, 0.9, 0.85, 0.95]))
        self.assertEqual(ood_res["auroc"], 1.0)
        self.assertEqual(ood_res["fpr_at_95_tpr"], 0.0)

        rows = [
            {"image_id": "a", "true_label": "scab", "pred_a": "rust", "action": "revise", "final": "scab", "risk_score": 0.4},
            {"image_id": "b", "true_label": "scab", "pred_a": "scab", "action": "retain", "final": "scab", "risk_score": 0.1},
            {"image_id": "c", "true_label": "healthy", "pred_a": "healthy", "action": "retain", "final": "healthy", "risk_score": 0.05},
            {"image_id": "d", "true_label": "rust", "pred_a": "scab", "action": "defer", "final": "", "risk_score": 0.9},
        ]
        m = compute_matched_coverage_metrics(rows, target_n=3)
        self.assertEqual(m["accepted"], 3)
        self.assertEqual(m["final_acc_on_accepted"], 1.0)
        self.assertEqual(m["errors_fixed"], 1)
        self.assertEqual(m["correct_lost"], 0)
        self.assertEqual(m["scab_final_acc"], 1.0)

    def test_app_helpers_and_quality_without_cv2(self):
        from PIL import Image
        from leafy.v2.app_helpers import inspect_upload, reference_v2
        from leafy.v2.quality import assess_image_quality

        img = Image.new("RGB", (64, 64), (10, 10, 10))
        q = assess_image_quality(img)
        self.assertFalse(q["ok"])
        info = inspect_upload(img, preview_mask=False)
        self.assertIn("quality", info)
        self.assertIn("has_cv2", info)

        with self.assertRaisesRegex(ValueError, "Unpinned"):
            reference_v2({"repo": "untrusted/repo", "source_revision": "deadbeef", "path": "x.jpg"})

        # Verify pure-NumPy fallback when cv2 is forced unavailable.
        with patch.dict("sys.modules", {"cv2": None}):
            q_nocv = assess_image_quality(img)
            self.assertFalse(q_nocv["ok"])
            self.assertGreaterEqual(len(q_nocv["warnings"]), 2)

