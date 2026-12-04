# Enterprise AutoML Platform

A reproducible, locally runnable MLOps reference implementation demonstrating tabular data validation, preprocessing, Optuna hyperparameter optimization, LightGBM model training, MLflow experiment tracking, model packaging, FastAPI inference, Docker deployment, automated testing, and prediction logging.

> **Scope:** This is a portfolio-scale reference implementation, not a claim of proven enterprise throughput or production service-level objectives. Spark is an optional CSV ingestion utility; model training currently runs locally with pandas, scikit-learn, and LightGBM. Prediction logs provide an operational foundation but do not implement statistical drift or concept-drift detection.

## Architecture

```text
CSV
 |
 v
Schema and target validation
 |
 v
Stratified development/test split
 |
 v
Preprocessing pipeline
(Imputation + one-hot encoding)
 |
 v
Optuna hyperparameter optimization
(Validation average precision / PR-AUC)
 |
 v
Refit best pipeline on development data
 |
 v
One-time held-out test evaluation
 |
 v
MLflow experiment tracking
(SQLite: parameters, metrics, model)
 |
 v
Model and metadata artifacts
 |
 v
FastAPI inference service
(/health, /model-info, /predict)
 |
 v
JSONL prediction event logging
 |
 v
Docker container
```

## Design decisions

- **Average precision for hyperparameter optimization:** Average precision is more informative than accuracy when positive examples are relatively rare. ROC-AUC, accuracy, precision, recall, and F1 are also reported.
- **Stratified three-way split:** Preserves class proportions across training, validation, and test datasets. The test set is excluded from hyperparameter selection to reduce optimistic evaluation.
- **Persisted scikit-learn Pipeline:** Keeps imputation, categorical encoding, and the estimator together, preventing training/serving preprocessing inconsistencies.
- **Optuna:** Searches a bounded hyperparameter space without requiring exhaustive grid search. No fixed optimization speedup is claimed.
- **MLflow with SQLite:** Provides persistent local experiment tracking without requiring a hosted tracking server.
- **FastAPI:** Provides typed request validation and interactive OpenAPI documentation.
- **JSONL prediction events:** Records timestamps, model versions, predictions, and scores for subsequent operational analysis. Raw feature values are intentionally excluded from prediction logs.
- **Docker:** Packages the inference service and its dependencies. The image expects trained model artifacts to exist before the build.

## Requirements

- Ubuntu Linux
- Python 3.10 or newer (tested with Python 3.12)
- `python3-venv`
- `python3-pip`
- Build tools and a C/C++ runtime compatible with LightGBM
- Docker (optional, for container execution)

## 1. Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/BrandonWilliams-ML/enterprise-automl-mlops.git
cd enterprise-automl

sudo apt update
sudo apt install -y python3 python3-venv python3-pip build-essential libgomp1

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

To leave the virtual environment:

```bash
deactivate
```

Activate it again before running project commands:

```bash
source .venv/bin/activate
```

## 2. Generate the sample dataset

The repository does not include a dataset. A reproducible sample dataset can be generated using scikit-learn's built-in Breast Cancer Wisconsin dataset:

```bash
python scripts/create_sample_data.py
```

The script generates:

```text
data/sample.csv
```

The target variable is encoded as:

- `1`: Malignant
- `0`: Benign

This dataset is intended for demonstrating the machine learning workflow. It is not a substitute for a domain-specific production dataset.

## 3. Train the model

Run the training pipeline:

```bash
python train.py --data data/sample.csv --target target --trials 20
```

For a shorter smoke test:

```bash
python train.py --data data/sample.csv --target target --trials 2
```

Training generates the following artifacts:

| Artifact | Description |
|---|---|
| `artifacts/model.joblib` | Serialized preprocessing and model pipeline |
| `artifacts/metadata.json` | Feature contract, model version, threshold, and evaluation metrics |
| `artifacts/optuna_trials.csv` | Optimization trial states, sampled parameters, and validation scores |
| `mlflow.db` | Local MLflow experiment-tracking database |

### Training and evaluation strategy

The dataset is divided into:

- 60% training data
- 20% validation data
- 20% test data

Optuna selects hyperparameters using validation average precision.

The selected pipeline is subsequently refitted on the combined 80% development dataset and evaluated once on the untouched 20% test dataset.

The test dataset is not used for hyperparameter selection. Increasing the number of optimization trials may provide a more meaningful search, but results depend on the dataset, search space, and available compute.

## 4. Inspect MLflow experiments

MLflow records training parameters, evaluation metrics, and model information in a local SQLite database.

Start the MLflow UI in a separate terminal with the virtual environment activated:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open:

```text
http://127.0.0.1:5000
```

Stop the tracking UI with `Ctrl+C`.

## 5. Run the inference API

Start the FastAPI application:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Model information

```bash
curl http://127.0.0.1:8000/model-info
```

### Generate a prediction request

The following command reads the first dataset row, excludes the target column, and formats the remaining features as a JSON request:

```bash
python - <<'PY'
import json
import pandas as pd

row = (
    pd.read_csv("data/sample.csv")
    .drop(columns=["target"])
    .iloc[0]
    .to_dict()
)

print(json.dumps({"features": row}))
PY
```

### Submit a prediction

The following example sends the first dataset row directly to the API:

```bash
python - <<'PY'
import pandas as pd
import requests

row = (
    pd.read_csv("data/sample.csv")
    .drop(columns=["target"])
    .iloc[0]
    .to_dict()
)

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"features": row},
    timeout=10,
)

response.raise_for_status()
print(response.json())
PY
```

The prediction endpoint validates the incoming feature schema and rejects missing or unexpected feature names with HTTP 422.

For other datasets, requests must use the feature schema expected by the trained model.

### API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Reports API and model health |
| GET | `/model-info` | Returns model metadata |
| POST | `/predict` | Validates input and returns a prediction |

Prediction responses include the predicted class, positive-class score, decision threshold, and model version.

Prediction events are written as JSONL records containing operational metadata. Raw input features are not included.

## 6. Run automated tests

Execute the test suite:

```bash
python -m pytest -v
```

The tests cover:

- Dataset loading and schema validation
- Missing feature handling
- Numeric and categorical preprocessing
- Prediction API responses
- Feature validation
- Prediction-event logging
- Evaluation functionality
- Training workflow behavior

## 7. Build and run Docker

Train the model first so that the `artifacts/` directory contains the required model and metadata.

Build the Docker image:

```bash
docker build -t enterprise-automl:1.0 .
```

Create a persistent volume for prediction logs:

```bash
docker volume create automl-logs
```

Run the container:

```bash
docker run --rm \
  -p 8000:8000 \
  -v automl-logs:/app/logs \
  enterprise-automl:1.0
```

Verify container health:

```bash
curl http://127.0.0.1:8000/health
```

The container runs as a non-root user. Prediction events are stored in the persistent `automl-logs` Docker volume and remain available across container recreation.

For a real deployment, additional controls would be necessary, including managed artifact storage, secrets management, image scanning, pinned base-image digests, TLS termination, authentication, resource limits, and workload-appropriate orchestration.

## Optional: Spark ingestion utility

Spark can be installed separately for experimentation with CSV ingestion:

```bash
sudo apt install openjdk-17-jre-headless
pip install pyspark
```

The `spark_pipeline.py` module exposes:

```python
load_big_data(path)
```

This function returns a Spark DataFrame.

Spark is currently an optional ingestion utility. The AutoML training workflow does not convert Spark DataFrames into distributed LightGBM training. Model training and evaluation remain local.

## Repository structure

```text
enterprise-automl/
├── automl_platform/
│   ├── __init__.py
│   ├── data.py
│   ├── pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   └── api.py
├── scripts/
│   └── create_sample_data.py
├── tests/
│   ├── test_api.py
│   ├── test_data.py
│   ├── test_evaluate.py
│   └── test_training.py
├── data/
│   └── sample.csv
├── artifacts/
│   ├── model.joblib
│   └── metadata.json
├── evaluation/
├── logs/
├── .github/
│   └── workflows/
│       └── ci.yml
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
├── requirements.txt
├── pyproject.toml
├── spark_pipeline.py
├── api.py
├── train.py
├── README.md
└── LICENSE
```

Generated datasets, local databases, prediction logs, and regenerable evaluation outputs are excluded from version control where configured. The trained inference model and metadata are included as repository artifacts.

## Continuous integration

The GitHub Actions workflow runs on pushes to the main or master branch, pull requests, and manual workflow dispatch.

The current workflow:

1. Checks out the repository.
2. Sets up Python 3.12.
3. Installs the required system dependency for LightGBM.
4. Installs Python dependencies.
5. Executes the automated test suite.
6. Builds the Docker image.

Additional quality gates such as linting, dependency vulnerability scanning, and integration testing can extend the workflow.

## Limitations and future engineering work

1. **Drift monitoring:** Add a monitoring job comparing production feature distributions with a versioned training baseline using Evidently or custom statistical tests.
2. **Model promotion:** Introduce promotion gates based on agreed business metrics and minimum precision or recall constraints.
3. **CI quality gates:** Add linting, dependency/security scanning, and broader integration tests.
4. **API security:** Add authentication, rate limiting, request-size limits, TLS, and secrets management before public exposure.
5. **Managed tracking and storage:** Move MLflow metadata and model artifacts to managed, backed-up storage for team use.
6. **Automated retraining:** Introduce scheduled or event-triggered retraining with data-quality and model-performance gates.
7. **Performance testing:** Add load tests and measure p50, p95, and p99 latency and throughput before making performance claims.
8. **Distributed processing:** Design and benchmark distributed feature processing and training separately when working with genuinely large datasets. Spark ingestion alone does not make model training distributed.

## License

See [LICENSE](LICENSE).

## Interpreting inference scores and thresholds

The API's `probability` field represents the estimator's positive-class score on a scale from 0 to 1. It is not guaranteed to be statistically calibrated.

The default decision threshold is 0.50 and serves as a baseline. In a business workflow, threshold selection should use validation data and explicitly defined error costs or operating constraints. The selected threshold should be recorded in model metadata.

The final test set must not be used to tune the decision threshold.

Model evaluation results should be interpreted in the context of the dataset size, class distribution, split strategy, and evaluation methodology. Strong results on a small demonstration dataset do not establish generalization to real-world production data.
