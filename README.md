# ML

Python machine learning pipeline for ingesting grouped student score CSV data, inspecting NumPy arrays, and running reproducible `scikit-learn` Bayesian (`GaussianNB`) and Support Vector Machine (`SVC`) classification experiments with safe JSON model persistence.

## Features

- **CSV & JSON Data Ingestion (`src/dataimport.py`)**: Context-managed UTF-8 CSV parsing with `csv.reader`, input validation, grouping of non-contiguous student rows via `defaultdict`, JSON import/export, and non-mutating conversion to 2D NumPy arrays.
- **Bayesian & SVM Experiments (`src/bayes.py`)**:
  - Per-student NumPy array inspection and descriptive statistics (`mean`, `std`, `min`, `max`).
  - `GaussianNB` classifier trained on grouped student score vectors.
  - Stratified train/test evaluations of `GaussianNB` and `SVC` on the scikit-learn Iris and Digits datasets.
  - **Safe JSON Model Persistence**: Replaces `pickle` serialization with strict JSON parameter serialization (`save_gaussian_nb` / `load_gaussian_nb`) to avoid CWE-502 arbitrary code execution risks on untrusted model files.
- **CLI Entry Point (`src/main.py`)**: Run the full pipeline or individual stages from any working directory.

## Project Layout

```text
.
├── src/
│   ├── __init__.py
│   ├── data/
│   │   └── jamestestcase1.csv  # Sample grouped student scores
│   ├── dataimport.py           # DataImporter (CSV/JSON/NumPy)
│   ├── bayes.py                # BayesianAnalyzer & safe JSON persistence
│   └── main.py                 # MLPipeline & argparse CLI
├── tests/
│   ├── test_dataimport.py
│   ├── test_bayes.py
│   └── test_main.py
├── pyproject.toml
└── requirements.txt
```

## Installation

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

Run the full pipeline using the bundled sample dataset:

```bash
python -m src.main
```

Export grouped scores and the verified Iris `GaussianNB` model to JSON:

```bash
python -m src.main \
  --input src/data/jamestestcase1.csv \
  --output /tmp/student_scores.json \
  --model-output /tmp/iris_gnb.json \
  --verbose
```

Skip the Iris/Digits benchmarks and only analyze the input CSV:

```bash
python -m src.main --input src/data/jamestestcase1.csv --skip-benchmarks
```

### Python API

```python
from src.bayes import BayesianAnalyzer
from src.dataimport import DataImporter

importer = DataImporter()
scores = importer.load_csv("src/data/jamestestcase1.csv")
arrays = importer.to_numpy(scores)

analyzer = BayesianAnalyzer(random_state=42)
stats = analyzer.summarize_students(arrays)
clf = analyzer.train_student_classifier(arrays)
digits_svm = analyzer.evaluate_digits_svm()
```

## Security Notes

- **No `pickle` deserialization**: The original code serialized models with `pickle.dumps`/`pickle.loads`. Because loading untrusted `pickle` payloads can execute arbitrary code (CWE-502), model persistence now uses schema-validated JSON (`save_gaussian_nb` / `load_gaussian_nb`).
- **Validated file inputs**: CSV and JSON loaders validate structure and numeric types explicitly and use context-managed UTF-8 file handles.

## Development

Run the test suite and linter:

```bash
python -m unittest discover -s tests -v
flake8 src tests --max-line-length=100
```

## Documentation

- [Wiki seed pages](wiki/Home.md), including [AI Lessons Learned](wiki/AI-Lessons-Learned.md) — to be published to the GitHub wiki
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)

## Licence

MIT — see [LICENSE](LICENSE).
