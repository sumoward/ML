"""Unit tests for src.dataimport."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.dataimport import DataImporter

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = REPO_ROOT / "src" / "data" / "jamestestcase1.csv"


class TestDataImporter(unittest.TestCase):
    """Test CSV/JSON loading, validation, and NumPy conversion."""

    def setUp(self) -> None:
        self.importer = DataImporter()

    def test_load_sample_csv(self) -> None:
        data = self.importer.load_csv(SAMPLE_CSV)
        self.assertEqual(
            data,
            {
                "id_1": [[1, 2, 3], [4, 5, 6]],
                "id_2": [[11, 22, 33], [44, 55, 66]],
                "id_3": [[111, 222, 333], [444, 555, 666]],
            },
        )

    def test_non_contiguous_and_prefix_overlapping_ids(self) -> None:
        csv_content = "id_1,1,2,3\nid_10,10,20,30\nid_1,4,5,6"
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "scores.csv"
            csv_path.write_text(csv_content, encoding="utf-8")
            data = self.importer.load_csv(csv_path)

        self.assertEqual(data["id_1"], [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(data["id_10"], [[10, 20, 30]])

    def test_skips_blank_lines_and_strips_whitespace(self) -> None:
        csv_content = "\n  id_1 , 1 , 2 , 3 \n\n  id_2 , 7 , 8 , 9 \n"
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "whitespace.csv"
            csv_path.write_text(csv_content, encoding="utf-8")
            data = self.importer.load_csv(csv_path)

        self.assertEqual(data, {"id_1": [[1, 2, 3]], "id_2": [[7, 8, 9]]})

    def test_load_csv_strips_utf8_bom(self) -> None:
        csv_content = "id_1,1,2,3\nid_1,4,5,6\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bom.csv"
            csv_path.write_text(csv_content, encoding="utf-8-sig")
            data = self.importer.load_csv(csv_path)

        self.assertEqual(data, {"id_1": [[1, 2, 3], [4, 5, 6]]})

    def test_load_csv_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.importer.load_csv("/nonexistent/path/missing.csv")

    def test_load_csv_invalid_integer_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bad.csv"
            csv_path.write_text("id_1,1,two,3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                self.importer.load_csv(csv_path)

    def test_load_csv_missing_scores_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "empty_scores.csv"
            csv_path.write_text("id_1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                self.importer.load_csv(csv_path)

    def test_json_roundtrip(self) -> None:
        original = {"id_1": [[1, 2, 3], [4, 5, 6]], "id_2": [[7, 8, 9]]}
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "nested" / "out.json"
            written = self.importer.save_json(original, json_path)
            self.assertTrue(written.is_file())
            reloaded = self.importer.load_json(written)
        self.assertEqual(reloaded, original)

    def test_load_json_rejects_invalid_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad.json"
            bad_path.write_text(json.dumps({"id_1": [["not", "ints"]]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.importer.load_json(bad_path)

    def test_to_numpy_does_not_mutate_input(self) -> None:
        original = {"id_1": [[1, 2, 3], [4, 5, 6]]}
        arrays = self.importer.to_numpy(original)

        self.assertIsInstance(original["id_1"], list)
        self.assertIsInstance(arrays["id_1"], np.ndarray)
        self.assertEqual(arrays["id_1"].shape, (2, 3))
        self.assertEqual(arrays["id_1"].dtype, np.int64)

    def test_to_numpy_rejects_ragged_rows(self) -> None:
        with self.assertRaises(ValueError):
            self.importer.to_numpy({"id_1": [[1, 2], [3, 4, 5]]})


if __name__ == "__main__":
    unittest.main()
