# Enterprise AutoML Platform

A reproducible, locally runnable tabular AutoML/MLOps reference implementation covering data validation, preprocessing, hyperparameter optimization, model evaluation, experiment tracking, model packaging, API inference, containerization, automated testing, and prediction-event logging.

This is a portfolio-scale reference implementation. It demonstrates an end-to-end ML lifecycle but does not claim enterprise-scale throughput, clinical validity, or a production service-level agreement. The optional Spark utility supports CSV ingestion only; model training runs locally with pandas, scikit-learn, and LightGBM.

## Results

The final model was evaluated once on the held-out test partition after hyperparameter selection using the validation partition.

| Item | Result |
|---|---:|
| Dataset | Breast Cancer Wisconsin (scikit-learn) |
| Total observations | 569 |
| Input features | 30 |
| Development observations | 455 |
| Held-out test observations | 114 |
| Training observations | 341 |
| Validation observations | 114 |
| Optuna trials | 20 |
| Selected decision threshold | 0.50 |
| Validation average precision | 0.9953 |
| **Test average precision (PR-AUC)** | **0.9944** |
| **Test ROC-AUC** | **0.9957** |
| Test accuracy | 97.37% |
| Test precision | 100.00% |
| Test recall | 92.86% |
| Test F1 | 0.9630 |
| Test F2 | 0.9420 |

The target is encoded as `1 = malignant` and `0 = benign`. The reported metrics describe this particular 114-observation test split. Because the dataset and test partition are small, these results should be interpreted as evidence that the workflow runs end to end—not as proof of robust generalization to new populations or clinical diagnostic performance. External validation and repeated evaluation on representative data would be required before making broader performance claims.

The estimator's returned positive-class score is expressed on a 0–1 scale but is not guaranteed to be statistically calibrated. The decision threshold used for this run is 0.50. A different operational threshold should be selected using validation data and explicit error costs or operating constraints, never tuned against the final test set.

## Architecture

```text
CSV
  -> schema and target validation
  -> stratified train / validation / test split
  -> preprocessing pipeline (imputation + categorical encoding)
  -> Optuna search using validation average precision
  -> refit best pipeline on development data
  -> one-time held-out test evaluation
  -> MLflow tracking (SQLite)
  -> artifacts/model.joblib + artifacts/metadata.json
  -> FastAPI (/health, /model-info, /predict)
  -> JSONL prediction-event log
  -> Docker image
```

## Design decisions

- **Average precision for model selection:** provides a precision-recall-oriented measure and is more informative than accuracy when positive examples are relatively uncommon. ROC-AUC, accuracy, precision, recall, F1, and F2 are also reported.
- **Stratified data splitting:** preserves class proportions across training, validation, and test partitions. The test partition is held out from hyperparameter selection.
- **Persisted scikit-learn pipeline:** packages preprocessing and the estimator together so training and inference apply the same transformations.
- **Optuna optimization:** searches a bounded LightGBM hyperparameter space using validation average precision. No fixed speedup over grid search is claimed.
- **MLflow with SQLite:** records local experiment parameters, metrics, and artifacts without requiring a hosted tracking service.
- **FastAPI:** exposes typed request validation and interactive OpenAPI documentation.
- **JSONL prediction events:** records timestamp, model version, prediction, score, and threshold for operational analysis while deliberately excluding raw feature values.
- **Docker:** packages the inference service and dependencies. The trained model artifacts must be present before building the image.

## Technology stack

- Python 3.12
- pandas, NumPy, scikit-learn
- LightGBM and Optuna
- MLflow with SQLite tracking
- joblib
- FastAPI and Uvicorn
- Docker
- pytest and GitHub Actions
- Optional PySpark CSV-ingestion utility

## Requirements

- Ubuntu Linux
- Python 3.10 or newer (tested with Python 3.12)
- `python3-venv`, `python3-pip`, `build-essential`, and `libgomp1`
- Docker (optional, for container execution)

## Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/BrandonWilliams-ML/enterprise-automl-mlops.git
cd enterprise-automl-mlops

sudo apt update
sudo apt install -y python3 python3-venv python3-pip build-essential libgomp1

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use `deactivate` to leave the virtual environment. Activate `.venv` again when starting a new terminal session.

## Generate the sample dataset

The repository does not include the source dataset. Generate a reproducible CSV from scikit-learn's built-in Breast Cancer Wisconsin dataset:

```bash
python scripts/create_sample_data.py
```

The script writes `data/sample.csv` with 30 input features and a binary `target` column. The target is encoded as `1 = malignant` and `0 = benign`. This dataset is intended for demonstration and is not a substitute for a domain-specific production dataset.

## Train and evaluate

Run the training workflow:

```bash
python train.py --data data/sample.csv --target target --trials 20
```

For a short smoke test, use `--trials 2`.

The workflow:

1. Validates the dataset schema and target.
2. Creates stratified training, validation, and held-out test partitions.
3. Fits preprocessing and LightGBM models during Optuna optimization using validation average precision.
4. Refits the selected pipeline on the combined development partition.
5. Evaluates the final pipeline once on the untouched test partition.
6. Logs experiment information to MLflow.
7. Writes the model and metadata artifacts.

Generated outputs include:

- `artifacts/model.joblib` — persisted preprocessing and estimator pipeline.
- `artifacts/metadata.json` — model version, feature contract, threshold, and evaluation metrics.
- `artifacts/optuna_trials.csv` — trial states, sampled parameters, and validation scores.
- `mlflow.db` — local MLflow tracking database.

The committed model and metadata artifacts represent the recorded run. Re-running training may produce different model parameters or metrics depending on the data, dependency versions, and optimization results.

## Inspect MLflow experiments

In a second terminal with the virtual environment active:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000> to inspect the experiment. Stop the UI with `Ctrl+C`.

## Run the API

Start the service from the repository root:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at <http://127.0.0.1:8000/docs>.

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Retrieve model metadata:

```bash
curl http://127.0.0.1:8000/model-info
```

Send a prediction using the first row of the generated dataset. The target column is excluded from the request:

```bash
python - <<'PY'
import pandas as pd
import requests

row = pd.read_csv("data/sample.csv").drop(columns=["target"]).iloc[0].to_dict()
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"features": row},
    timeout=10,
)
response.raise_for_status()
print(response.json())
PY
```

The API validates the submitted feature schema and rejects missing or unexpected feature names with HTTP 422. Requests must use the feature schema expected by the persisted model.

## Run tests

```bash
python -m pytest -v
```

The recorded test run completed with **25 passed** and one non-failing dependency deprecation warning. The suite covers data validation, preprocessing, API behavior, prediction handling, evaluation, and training-related behavior.

## Build and run with Docker

Train the model first if the required model artifacts are not already present. Then build and run the container:

```bash
docker build -t enterprise-automl:1.0 .
mkdir -p logs
docker run --rm -p 8000:8000 -v "$(pwd)/logs:/app/logs" enterprise-automl:1.0
```

The API is then available at <http://127.0.0.1:8000>. The container runs as a non-root user and includes a health check.

A real deployment would additionally require controls such as managed artifact storage, secrets management, image and dependency scanning, TLS termination, authentication, resource limits, centralized observability, and an orchestrator appropriate to the workload.

## Optional Spark ingestion utility

For experimentation with Spark CSV ingestion, install Java and PySpark separately. For example:

```bash
sudo apt install openjdk-17-jre-headless
pip install pyspark
```

`spark_pipeline.py` exposes `load_big_data(path)` and returns a Spark DataFrame. It is an ingestion utility only; it does not provide distributed LightGBM training. The AutoML training path remains local.

## Repository layout

```text
.
├── automl_platform/
│   ├── data.py
│   ├── pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   └── api.py
├── scripts/
│   └── create_sample_data.py
├── tests/
├── artifacts/
│   ├── model.joblib
│   └── metadata.json
├── data/                  # generated locally; git-ignored
├── logs/                  # runtime prediction events; git-ignored
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
├── pyproject.toml
├── spark_pipeline.py
├── api.py
└── train.py
```

## Current limitations and next engineering steps

1. **External validation:** evaluate on larger, independent, representative datasets and use repeated or nested cross-validation to better characterize variability.
2. **Model governance:** add model approval and promotion gates based on predefined validation criteria.
3. **Monitoring:** add feature and prediction distribution monitoring, delayed-label performance tracking, and alerting. JSONL prediction events alone do not constitute drift detection.
4. **Security:** add authentication, authorization, rate limiting, request-size limits, TLS, and managed secrets before public exposure.
5. **Managed infrastructure:** move MLflow metadata and model artifacts to durable, backed-up storage for team use.
6. **Retraining controls:** add scheduled or event-triggered retraining with data-quality and model-performance gates.
7. **Performance testing:** measure latency percentiles, throughput, and resource use before making serving-performance claims.
8. **Distributed processing:** design and benchmark distributed feature processing and training separately if genuinely large-scale workloads are required.

## License

See [LICENSE](LICENSE).
