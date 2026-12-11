"""CLI entry point orchestrating student data import and ML classification demos."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from src.bayes import BayesianAnalyzer, EvaluationResult
from src.dataimport import DataImporter

DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "jamestestcase1.csv"


class MLPipeline:
    """End-to-end pipeline for student score ingestion and scikit-learn experiments."""

    def __init__(self, random_state: int = 42) -> None:
        self.importer = DataImporter()
        self.analyzer = BayesianAnalyzer(random_state=random_state)

    def run(
        self,
        input_csv: Path,
        output_json: Path | None = None,
        model_output: Path | None = None,
        run_benchmarks: bool = True,
    ) -> dict[str, object]:
        """Execute the data import, NumPy inspection, student classifier, and benchmarks."""
        if model_output is not None and not run_benchmarks:
            raise ValueError("model_output cannot be set when run_benchmarks is False")

        resolved_input = Path(input_csv).resolve()
        resolved_output = Path(output_json).resolve() if output_json is not None else None
        resolved_model = Path(model_output).resolve() if model_output is not None else None

        if resolved_output is not None and resolved_output == resolved_input:
            raise ValueError("output_json cannot be the same path as input_csv")
        if resolved_model is not None and resolved_model == resolved_input:
            raise ValueError("model_output cannot be the same path as input_csv")
        if (
            resolved_output is not None
            and resolved_model is not None
            and resolved_output == resolved_model
        ):
            raise ValueError("output_json and model_output must be different paths")

        student_scores = self.importer.load_csv(input_csv)
        arrays = self.analyzer.convert_to_numpy(student_scores)
        array_summaries = self.analyzer.inspect_arrays(arrays)
        student_stats = self.analyzer.summarize_students(arrays)

        student_clf = None
        if len(arrays) >= 2:
            student_clf = self.analyzer.train_student_classifier(arrays)

        if output_json is not None:
            self.importer.save_json(student_scores, output_json)

        benchmark_results: list[EvaluationResult] = []
        persistence_ok: bool | None = None
        if run_benchmarks:
            benchmark_results.extend(self.analyzer.evaluate_iris_models())
            benchmark_results.append(self.analyzer.evaluate_digits_bayes())
            benchmark_results.append(self.analyzer.evaluate_digits_svm())
            persistence_ok = self.analyzer.verify_persistence(model_path=model_output)

        return {
            "students": student_scores,
            "array_summaries": array_summaries,
            "student_stats": student_stats,
            "student_classifier": student_clf,
            "benchmarks": benchmark_results,
            "persistence_ok": persistence_ok,
        }


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="ml-pipeline",
        description="Import grouped student scores and run Bayesian/SVM classification demos.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to input CSV file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to export grouped student scores as JSON.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=None,
        help="Optional path to save the verified Iris GaussianNB JSON model.",
    )
    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="Skip Iris/Digits scikit-learn benchmark evaluations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/test splits (default: 42).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable informational logging.",
    )
    return parser


def format_report(results: dict[str, object]) -> str:
    """Format pipeline results into a human-readable summary."""
    lines: list[str] = ["Student Score Summary:"]
    student_stats = results["student_stats"]
    array_summaries = results["array_summaries"]

    for student_id, stats in student_stats.items():
        summary = array_summaries[student_id]
        lines.append(
            f"  {student_id}: shape={summary.shape} dtype={summary.dtype} "
            f"mean={stats.mean:.2f} std={stats.std:.2f} "
            f"min={stats.min_score} max={stats.max_score}"
        )

    student_clf = results["student_classifier"]
    if student_clf is not None:
        lines.append(
            f"\nStudent GaussianNB classifier trained on {len(student_clf.classes_)} classes: "
            f"{student_clf.classes_.tolist()}"
        )

    benchmarks = results["benchmarks"]
    if benchmarks:
        lines.append("\nScikit-learn Benchmark Results:")
        for item in benchmarks:
            lines.append(
                f"  [{item.dataset}] {item.model}: accuracy={item.accuracy:.2%} "
                f"(train={item.train_samples}, test={item.test_samples}, "
                f"sample pred={item.sample_prediction} actual={item.sample_actual})"
            )

    persistence_ok = results["persistence_ok"]
    if persistence_ok is not None:
        status = "PASSED" if persistence_ok else "FAILED"
        lines.append(f"\nSafe JSON Model Persistence Check: {status}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.skip_benchmarks and args.model_output is not None:
        parser.error("--model-output cannot be used with --skip-benchmarks")

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    pipeline = MLPipeline(random_state=args.seed)
    results = pipeline.run(
        input_csv=args.input,
        output_json=args.output,
        model_output=args.model_output,
        run_benchmarks=not args.skip_benchmarks,
    )
    print(format_report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
