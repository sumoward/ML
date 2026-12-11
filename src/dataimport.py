"""CSV and JSON ingestion utilities for grouped student score datasets."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import logging
from pathlib import Path
from typing import Mapping

import numpy as np

logger = logging.getLogger(__name__)

StudentScores = dict[str, list[list[int]]]


class DataImporter:
    """Load, group, validate, and export student score datasets."""

    def load_csv(self, file_path: str | Path) -> StudentScores:
        """Read a CSV of ``student_id,score1,score2,...`` rows grouped by student ID.

        Blank lines are skipped and surrounding whitespace is stripped. Non-contiguous
        rows with the same student ID are merged under the same key.

        Args:
            file_path: Path to the input CSV file.

        Returns:
            Mapping of student identifier to a list of integer score rows.

        Raises:
            FileNotFoundError: If ``file_path`` does not exist.
            ValueError: If any non-empty row has an empty student ID, no scores,
                or a non-integer score value.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"CSV file not found: {path}")

        grouped: defaultdict[str, list[list[int]]] = defaultdict(list)

        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            for line_num, raw_row in enumerate(reader, start=1):
                if not raw_row or all(not cell.strip() for cell in raw_row):
                    continue

                student_id = raw_row[0].strip()
                if not student_id:
                    raise ValueError(f"Line {line_num}: missing student identifier")

                score_cells = [cell.strip() for cell in raw_row[1:]]
                if not score_cells or any(cell == "" for cell in score_cells):
                    raise ValueError(
                        f"Line {line_num}: student '{student_id}' has missing score values"
                    )

                try:
                    scores = [int(cell) for cell in score_cells]
                except ValueError as exc:
                    raise ValueError(
                        f"Line {line_num}: invalid integer score for '{student_id}': {raw_row[1:]}"
                    ) from exc

                grouped[student_id].append(scores)

        result = dict(grouped)
        logger.info("Loaded %d students from %s", len(result), path)
        return result

    def save_json(self, data: Mapping[str, list[list[int]]], file_path: str | Path) -> Path:
        """Write grouped student scores to a UTF-8 JSON file.

        Args:
            data: Mapping of student identifier to score rows.
            file_path: Destination JSON file path.

        Returns:
            Resolved path to the written file.
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(dict(data), handle, indent=2)
        logger.info("Saved %d student records to %s", len(data), path)
        return path

    def load_json(self, file_path: str | Path) -> StudentScores:
        """Load and validate grouped student scores from a JSON file.

        Args:
            file_path: Path to the input JSON file.

        Returns:
            Validated mapping of student identifier to integer score rows.

        Raises:
            FileNotFoundError: If ``file_path`` does not exist.
            ValueError: If the JSON structure is not ``dict[str, list[list[int]]]``.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"JSON file not found: {path}")

        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)

        if not isinstance(raw, dict):
            raise ValueError("Expected top-level JSON object mapping student IDs to score lists")

        validated: StudentScores = {}
        for student_id, rows in raw.items():
            if not isinstance(student_id, str) or not student_id.strip():
                raise ValueError(f"Invalid student ID in JSON: {student_id!r}")
            if not isinstance(rows, list):
                raise ValueError(f"Expected list of score rows for '{student_id}'")

            parsed_rows: list[list[int]] = []
            for row in rows:
                if not isinstance(row, list) or not all(
                    isinstance(val, int) and not isinstance(val, bool) for val in row
                ):
                    raise ValueError(
                        f"Expected list of integer scores for '{student_id}', got {row!r}"
                    )
                parsed_rows.append(list(row))
            validated[student_id] = parsed_rows

        return validated

    @staticmethod
    def to_numpy(student_data: Mapping[str, list[list[int]]]) -> dict[str, np.ndarray]:
        """Convert grouped student score lists into 2D NumPy integer arrays.

        Does not mutate ``student_data``.

        Args:
            student_data: Mapping of student identifier to score rows.

        Returns:
            New dictionary mapping each student ID to an ``np.ndarray`` of shape
            ``(n_rows, n_features)``.

        Raises:
            ValueError: If a student has no rows or rows with inconsistent lengths.
        """
        arrays: dict[str, np.ndarray] = {}
        for student_id, rows in student_data.items():
            if not rows:
                raise ValueError(f"Student '{student_id}' has no score rows")
            row_lengths = {len(row) for row in rows}
            if len(row_lengths) != 1 or 0 in row_lengths:
                raise ValueError(
                    f"Student '{student_id}' has inconsistent or empty score rows"
                )
            arrays[student_id] = np.asarray(rows, dtype=np.int64)
        return arrays
