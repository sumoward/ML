"""Integration tests for src.main CLI and MLPipeline."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.main import DEFAULT_INPUT, MLPipeline, main


class TestMainCLI(unittest.TestCase):
    """Test end-to-end pipeline execution and CLI flags."""

    def test_pipeline_runs_end_to_end(self) -> None:
        pipeline = MLPipeline(random_state=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "scores.json"
            out_model = Path(tmpdir) / "model.json"
            results = pipeline.run(
                input_csv=DEFAULT_INPUT,
                output_json=out_json,
                model_output=out_model,
                run_benchmarks=True,
            )
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_model.is_file())

        self.assertEqual(len(results["students"]), 3)
        self.assertEqual(len(results["benchmarks"]), 4)
        self.assertTrue(results["persistence_ok"])

    def test_cli_main_skip_benchmarks(self) -> None:
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            exit_code = main(["--input", str(DEFAULT_INPUT), "--skip-benchmarks"])

        self.assertEqual(exit_code, 0)
        output = stdout.getvalue()
        self.assertIn("Student Score Summary:", output)
        self.assertIn("id_1:", output)
        self.assertNotIn("Scikit-learn Benchmark Results:", output)

    def test_skip_benchmarks_with_model_output_fails(self) -> None:
        pipeline = MLPipeline(random_state=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.json"
            with self.assertRaises(ValueError):
                pipeline.run(
                    input_csv=DEFAULT_INPUT,
                    model_output=model_path,
                    run_benchmarks=False,
                )
            with self.assertRaises(SystemExit) as ctx:
                main(
                    [
                        "--input",
                        str(DEFAULT_INPUT),
                        "--skip-benchmarks",
                        "--model-output",
                        str(model_path),
                    ]
                )
            self.assertEqual(ctx.exception.code, 2)
            self.assertFalse(model_path.exists())

    def test_overlapping_paths_raise_without_overwriting(self) -> None:
        pipeline = MLPipeline(random_state=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "scores.csv"
            original_csv = "id_1,1,2,3\nid_2,4,5,6\n"
            csv_path.write_text(original_csv, encoding="utf-8")
            shared_out = Path(tmpdir) / "shared.json"

            with self.assertRaises(ValueError):
                pipeline.run(input_csv=csv_path, output_json=csv_path, run_benchmarks=False)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), original_csv)

            with self.assertRaises(ValueError):
                pipeline.run(input_csv=csv_path, model_output=csv_path, run_benchmarks=True)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), original_csv)

            with self.assertRaises(ValueError):
                pipeline.run(
                    input_csv=csv_path,
                    output_json=shared_out,
                    model_output=shared_out,
                    run_benchmarks=True,
                )
            self.assertFalse(shared_out.exists())

    def test_invalid_ragged_scores_do_not_overwrite_prior_export(self) -> None:
        pipeline = MLPipeline(random_state=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            ragged_csv = Path(tmpdir) / "ragged.csv"
            ragged_csv.write_text("id_1,1,2\nid_1,3,4,5\n", encoding="utf-8")
            existing_out = Path(tmpdir) / "export.json"
            existing_out.write_text('{"previous": [[9, 9]]}', encoding="utf-8")

            with self.assertRaises(ValueError):
                pipeline.run(
                    input_csv=ragged_csv,
                    output_json=existing_out,
                    run_benchmarks=False,
                )
            self.assertEqual(existing_out.read_text(encoding="utf-8"), '{"previous": [[9, 9]]}')


if __name__ == "__main__":
    unittest.main()
