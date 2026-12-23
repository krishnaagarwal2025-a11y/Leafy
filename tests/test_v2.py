"""Regression checks for the separate V2 dataset and training split."""

import unittest
from pathlib import Path
from unittest.mock import patch

from leafy.cornell import records
from leafy.v2.data import close_match, screen
from leafy.v2.train import checked_rows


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
