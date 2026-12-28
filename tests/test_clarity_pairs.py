"""Check the visual review layout without accessing any trained models or data."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from clarity_pairs import review_order


class ReviewTests(unittest.TestCase):
    def test_balanced_and_repeatable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "key.json"
            rows = review_order(path)
            self.assertEqual(rows, review_order(path))
            self.assertEqual(len(rows), 32)
            for seed in (28, 128):
                ids = [row["index"] for row in rows if row["seed"] == seed]
                self.assertEqual(sorted(ids), list(range(16)))
                for offset in range(0, 32, 8):
                    sides = [r["left"] for r in rows[offset:offset+8] if r["seed"] == seed]
                    self.assertEqual(Counter(sides), {"C": 2, "C-R": 2})

    def test_invalid_key_fails_instead_of_reshuffling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "key.json"
            review_order(path)
            original = path.read_text()
            for field, value in (("index", 99), ("left", "unknown")):
                key = json.loads(original)
                key["pairs"][0][field] = value
                path.write_text(json.dumps(key))
                with self.assertRaises(ValueError):
                    review_order(path)
                self.assertEqual(json.loads(path.read_text()), key)
