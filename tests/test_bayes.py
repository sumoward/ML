"""Unit tests for src.bayes."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.naive_bayes import GaussianNB

from src.bayes import BayesianAnalyzer, load_gaussian_nb, save_gaussian_nb
from src.dataimport import DataImporter

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = REPO_ROOT / "src" / "data" / "jamestestcase1.csv"


class TestBayesianAnalyzer(unittest.TestCase):
    """Test ML evaluations, student stats, and safe JSON model persistence."""

    def setUp(self) -> None:
        self.analyzer = BayesianAnalyzer(random_state=42)
        self.importer = DataImporter()

    def test_default_data_is_not_shared_across_instances(self) -> None:
        a = BayesianAnalyzer()
        b = BayesianAnalyzer()
        a.data["id_1"] = [[1, 2, 3]]
        self.assertEqual(b.data, {})

    def test_import_json_uses_provided_filename(self) -> None:
        expected = {"student_a": [[10, 20], [30, 40]]}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "custom_name.json"
            self.importer.save_json(expected, path)
            loaded = self.analyzer.import_json(path)
        self.assertEqual(loaded, expected)

    def test_inspect_and_summarize_students(self) -> None:
        scores = self.importer.load_csv(SAMPLE_CSV)
        arrays = self.analyzer.convert_to_numpy(scores)

        summaries = self.analyzer.inspect_arrays(arrays)
        self.assertEqual(set(summaries.keys()), {"id_1", "id_2", "id_3"})
        self.assertEqual(summaries["id_1"].shape, (2, 3))
        self.assertEqual(summaries["id_1"].ndim, 2)
        self.assertEqual(summaries["id_1"].size, 6)

        stats = self.analyzer.summarize_students(arrays)
        self.assertAlmostEqual(stats["id_1"].mean, 3.5)
        self.assertEqual(stats["id_1"].min_score, 1)
        self.assertEqual(stats["id_1"].max_score, 6)

    def test_train_student_classifier(self) -> None:
        scores = self.importer.load_csv(SAMPLE_CSV)
        arrays = self.analyzer.convert_to_numpy(scores)
        clf = self.analyzer.train_student_classifier(arrays)

        pred = clf.predict(np.array([[2, 3, 4], [500, 600, 700]]))
        self.assertEqual(list(pred), ["id_1", "id_3"])

    def test_evaluate_digits_svm_and_bayes(self) -> None:
        svm_result = self.analyzer.evaluate_digits_svm()
        bayes_result = self.analyzer.evaluate_digits_bayes()

        self.assertEqual(svm_result.dataset, "digits")
        self.assertGreater(svm_result.accuracy, 0.95)
        self.assertEqual(bayes_result.dataset, "digits")
        self.assertGreater(bayes_result.accuracy, 0.75)

    def test_evaluate_iris_models(self) -> None:
        results = self.analyzer.evaluate_iris_models()
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertEqual(result.dataset, "iris")
            self.assertGreater(result.accuracy, 0.85)

    def test_safe_json_persistence_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "iris_gnb.json"
            self.assertTrue(self.analyzer.verify_persistence(model_path=model_path))
            self.assertTrue(model_path.is_file())

            payload = json.loads(model_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["model_type"], "GaussianNB")
            self.assertEqual(payload["schema_version"], 1)

    def test_load_gaussian_nb_rejects_invalid_model_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_model.json"
            bad_path.write_text(json.dumps({"model_type": "Other"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_gaussian_nb(bad_path)

    def test_save_gaussian_nb_rejects_unfitted_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(Exception):
                save_gaussian_nb(GaussianNB(), Path(tmpdir) / "unfitted.json")


if __name__ == "__main__":
    unittest.main()
