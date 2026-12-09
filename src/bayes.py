"""Machine learning experiments, student score analysis, and safe model persistence."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import tempfile
from typing import Mapping

import numpy as np
from sklearn import datasets, svm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import Bunch
from sklearn.utils.validation import check_is_fitted

from src.dataimport import DataImporter, StudentScores

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EvaluationResult:
    """Summary metrics from a train/test classification experiment."""

    dataset: str
    model: str
    train_samples: int
    test_samples: int
    accuracy: float
    sample_prediction: int
    sample_actual: int


@dataclass(frozen=True)
class ArraySummary:
    """Structural metadata for a NumPy array."""

    ndim: int
    shape: tuple[int, ...]
    size: int
    dtype: str
    itemsize: int


@dataclass(frozen=True)
class StudentStats:
    """Descriptive statistics for a single student's score matrix."""

    student_id: str
    n_rows: int
    n_features: int
    mean: float
    std: float
    min_score: int
    max_score: int


def save_gaussian_nb(model: GaussianNB, file_path: str | Path) -> Path:
    """Serialize a fitted ``GaussianNB`` model to JSON without using ``pickle``.

    Using strict JSON parameter serialization avoids CWE-502 (arbitrary code
    execution when loading untrusted ``pickle`` files).

    Args:
        model: A fitted :class:`sklearn.naive_bayes.GaussianNB` instance.
        file_path: Destination JSON file path.

    Returns:
        Path to the saved model file.
    """
    check_is_fitted(model)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_type": "GaussianNB",
        "var_smoothing": float(model.var_smoothing),
        "classes": model.classes_.tolist(),
        "class_prior": model.class_prior_.tolist(),
        "class_count": model.class_count_.tolist(),
        "theta": model.theta_.tolist(),
        "var": model.var_.tolist(),
        "epsilon": float(model.epsilon_),
        "n_features_in": int(model.n_features_in_),
    }

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    logger.info("Saved GaussianNB model to %s", path)
    return path


def load_gaussian_nb(file_path: str | Path) -> GaussianNB:
    """Load a ``GaussianNB`` model previously saved with :func:`save_gaussian_nb`.

    Args:
        file_path: Path to the JSON model file.

    Returns:
        Reconstructed, ready-to-predict :class:`sklearn.naive_bayes.GaussianNB`.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the JSON schema or model type is invalid.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError("Model file must contain a JSON object")
    if payload.get("model_type") != "GaussianNB":
        raise ValueError(f"Unsupported model_type: {payload.get('model_type')!r}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {payload.get('schema_version')!r}")

    required_keys = (
        "var_smoothing",
        "classes",
        "class_prior",
        "class_count",
        "theta",
        "var",
        "epsilon",
        "n_features_in",
    )
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise ValueError(f"Model file is missing required keys: {missing}")

    model = GaussianNB(var_smoothing=float(payload["var_smoothing"]))
    model.classes_ = np.asarray(payload["classes"])
    model.class_prior_ = np.asarray(payload["class_prior"], dtype=np.float64)
    model.class_count_ = np.asarray(payload["class_count"], dtype=np.float64)
    model.theta_ = np.asarray(payload["theta"], dtype=np.float64)
    model.var_ = np.asarray(payload["var"], dtype=np.float64)
    model.epsilon_ = float(payload["epsilon"])
    model.n_features_in_ = int(payload["n_features_in"])

    n_classes = len(model.classes_)
    expected_shape = (n_classes, model.n_features_in_)
    if model.theta_.shape != expected_shape or model.var_.shape != expected_shape:
        raise ValueError(
            f"Inconsistent parameter shapes: expected {expected_shape}, "
            f"got theta={model.theta_.shape}, var={model.var_.shape}"
        )

    return model


class BayesianAnalyzer:
    """Run Bayesian & SVM classification experiments and analyze student score arrays."""

    def __init__(
        self,
        data: StudentScores | None = None,
        random_state: int = 42,
    ) -> None:
        self.data: StudentScores = dict(data) if data is not None else {}
        self.random_state = random_state
        self._importer = DataImporter()
        self._iris: Bunch | None = None
        self._digits: Bunch | None = None

    @property
    def iris(self) -> Bunch:
        """Lazily load the scikit-learn Iris dataset."""
        if self._iris is None:
            self._iris = datasets.load_iris()
        return self._iris

    @property
    def digits(self) -> Bunch:
        """Lazily load the scikit-learn Digits dataset."""
        if self._digits is None:
            self._digits = datasets.load_digits()
        return self._digits

    def import_json(self, filename: str | Path) -> StudentScores:
        """Load grouped student scores from ``filename``."""
        return self._importer.load_json(filename)

    def convert_to_numpy(
        self, student_data: Mapping[str, list[list[int]]]
    ) -> dict[str, np.ndarray]:
        """Convert grouped student scores to NumPy arrays without mutating input."""
        return self._importer.to_numpy(student_data)

    @staticmethod
    def inspect_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, ArraySummary]:
        """Return NumPy array metadata for every student in ``arrays``."""
        return {
            student_id: ArraySummary(
                ndim=arr.ndim,
                shape=arr.shape,
                size=arr.size,
                dtype=str(arr.dtype),
                itemsize=arr.itemsize,
            )
            for student_id, arr in arrays.items()
        }

    @staticmethod
    def summarize_students(arrays: Mapping[str, np.ndarray]) -> dict[str, StudentStats]:
        """Compute descriptive statistics for every student's score matrix."""
        summaries: dict[str, StudentStats] = {}
        for student_id, arr in arrays.items():
            if arr.ndim != 2:
                raise ValueError(
                    f"Expected 2D array for '{student_id}', got shape {arr.shape}"
                )
            summaries[student_id] = StudentStats(
                student_id=student_id,
                n_rows=int(arr.shape[0]),
                n_features=int(arr.shape[1]),
                mean=float(np.mean(arr)),
                std=float(np.std(arr)),
                min_score=int(np.min(arr)),
                max_score=int(np.max(arr)),
            )
        return summaries

    @staticmethod
    def train_student_classifier(arrays: Mapping[str, np.ndarray]) -> GaussianNB:
        """Fit a ``GaussianNB`` classifier to identify students from score vectors.

        Args:
            arrays: Mapping of student ID to 2D score array ``(n_rows, n_features)``.

        Returns:
            Fitted :class:`sklearn.naive_bayes.GaussianNB` classifier.

        Raises:
            ValueError: If fewer than two students are provided or feature counts differ.
        """
        if len(arrays) < 2:
            raise ValueError("At least two students are required to train a classifier")

        feature_counts = {arr.shape[1] for arr in arrays.values() if arr.ndim == 2}
        if len(feature_counts) != 1:
            raise ValueError("All student score matrices must be 2D with equal feature counts")

        features = np.vstack(list(arrays.values()))
        labels = np.concatenate(
            [np.full(arr.shape[0], student_id) for student_id, arr in arrays.items()]
        )

        clf = GaussianNB()
        clf.fit(features, labels)
        return clf

    def evaluate_digits_svm(self, test_size: float = 0.2) -> EvaluationResult:
        """Evaluate an RBF Support Vector Classifier on the Digits dataset."""
        x_train, x_test, y_train, y_test = train_test_split(
            self.digits.data,
            self.digits.target,
            test_size=test_size,
            random_state=self.random_state,
            stratify=self.digits.target,
        )
        clf = svm.SVC(gamma=0.001, C=100.0)
        clf.fit(x_train, y_train)
        predictions = clf.predict(x_test)
        sample_pred = int(clf.predict(x_test[-1:])[0])

        return EvaluationResult(
            dataset="digits",
            model="SVC(gamma=0.001, C=100.0)",
            train_samples=len(x_train),
            test_samples=len(x_test),
            accuracy=float(accuracy_score(y_test, predictions)),
            sample_prediction=sample_pred,
            sample_actual=int(y_test[-1]),
        )

    def evaluate_digits_bayes(self, test_size: float = 0.2) -> EvaluationResult:
        """Evaluate a Gaussian Naive Bayes classifier on the Digits dataset."""
        x_train, x_test, y_train, y_test = train_test_split(
            self.digits.data,
            self.digits.target,
            test_size=test_size,
            random_state=self.random_state,
            stratify=self.digits.target,
        )
        clf = GaussianNB()
        clf.fit(x_train, y_train)
        predictions = clf.predict(x_test)
        sample_pred = int(clf.predict(x_test[-1:])[0])

        return EvaluationResult(
            dataset="digits",
            model="GaussianNB",
            train_samples=len(x_train),
            test_samples=len(x_test),
            accuracy=float(accuracy_score(y_test, predictions)),
            sample_prediction=sample_pred,
            sample_actual=int(y_test[-1]),
        )

    def evaluate_iris_models(self, test_size: float = 0.2) -> list[EvaluationResult]:
        """Compare Gaussian Naive Bayes and scaled SVC on the Iris dataset."""
        x_train, x_test, y_train, y_test = train_test_split(
            self.iris.data,
            self.iris.target,
            test_size=test_size,
            random_state=self.random_state,
            stratify=self.iris.target,
        )
        models: list[tuple[str, object]] = [
            ("GaussianNB", GaussianNB()),
            (
                "Pipeline(StandardScaler, SVC)",
                Pipeline([("scaler", StandardScaler()), ("svc", svm.SVC(gamma="scale"))]),
            ),
        ]

        results: list[EvaluationResult] = []
        for name, estimator in models:
            estimator.fit(x_train, y_train)
            predictions = estimator.predict(x_test)
            sample_pred = int(estimator.predict(x_test[:1])[0])
            results.append(
                EvaluationResult(
                    dataset="iris",
                    model=name,
                    train_samples=len(x_train),
                    test_samples=len(x_test),
                    accuracy=float(accuracy_score(y_test, predictions)),
                    sample_prediction=sample_pred,
                    sample_actual=int(y_test[0]),
                )
            )
        return results

    def verify_persistence(self, model_path: str | Path | None = None) -> bool:
        """Verify safe JSON round-trip persistence for a fitted ``GaussianNB`` model."""
        clf = GaussianNB()
        clf.fit(self.iris.data, self.iris.target)
        expected = clf.predict(self.iris.data)

        if model_path is not None:
            saved = save_gaussian_nb(clf, model_path)
            reloaded = load_gaussian_nb(saved)
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                saved = save_gaussian_nb(clf, Path(tmpdir) / "gaussian_nb.json")
                reloaded = load_gaussian_nb(saved)

        actual = reloaded.predict(self.iris.data)
        return bool(np.array_equal(expected, actual))
