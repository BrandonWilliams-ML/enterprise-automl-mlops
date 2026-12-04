import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd

from mlflow.models import infer_signature

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import train_test_split

from automl_platform.data import load_dataset
from automl_platform.pipeline import build_pipeline


DEFAULT_DECISION_THRESHOLD = 0.5


def classification_metrics(
    y_true,
    probabilities,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> dict[str, float]:

    predictions = (probabilities >= threshold).astype(int)

    return {
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f2": float(
            fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0,
            )
        ),
    }


def run_training(
    data_path: str,
    target: str,
    n_trials: int = 20,
    artifact_dir: str = "artifacts",
    tracking_uri: str | None = None,
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
):

    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")

    if not 0.0 <= decision_threshold <= 1.0:
        raise ValueError(
            "decision_threshold must be between 0 and 1."
        )

    X, y = load_dataset(data_path, target)

    if y.value_counts().min() < 4:
        raise ValueError(
            "Each target class needs at least four rows."
        )

    # Reserve the final test partition.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Split development data into training and validation.
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=42,
        stratify=y_dev,
    )

    tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:///mlflow.db",
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("enterprise-automl")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.15, log=True
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", 15, 63
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 12
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 60
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.7, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.7, 1.0
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-3, 10.0, log=True
            ),
        }

        pipeline = build_pipeline(X_train, params)

        pipeline.fit(X_train, y_train)

        validation_probabilities = pipeline.predict_proba(
            X_val
        )[:, 1]

        score = average_precision_score(
            y_val,
            validation_probabilities,
        )

        trial.set_user_attr(
            "validation_average_precision",
            float(score),
        )

        return score

    study = optuna.create_study(
        direction="maximize",
        study_name="lightgbm-pr-auc",
    )

    study.optimize(
        objective,
        n_trials=n_trials,
    )

    # Refit on the complete development partition.
    final_model = build_pipeline(
        X_dev,
        study.best_params,
    )

    final_model.fit(X_dev, y_dev)

    # Evaluate once on the untouched test partition.
    test_probabilities = final_model.predict_proba(
        X_test
    )[:, 1]

    test_metrics = classification_metrics(
        y_test,
        test_probabilities,
        threshold=decision_threshold,
    )

    output = Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)

    model_path = output / "model.joblib"
    metadata_path = output / "metadata.json"
    trials_path = output / "optuna_trials.csv"

    joblib.dump(final_model, model_path)

    created_at = datetime.now(timezone.utc)

    metadata = {
        "model_version": created_at.strftime(
            "%Y%m%dT%H%M%SZ"
        ),
        "created_at_utc": created_at.isoformat(),
        "target_column": target,
        "feature_names": X.columns.tolist(),
        "feature_dtypes": {
            column: str(X[column].dtype)
            for column in X.columns
        },
        "positive_class": 1,

        # Canonical threshold used by API and evaluator.
        "decision_threshold": float(decision_threshold),

        "optimization_metric": "validation_average_precision",
        "best_validation_average_precision": float(
            study.best_value
        ),
        "test_metrics": test_metrics,
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_trials": int(n_trials),

        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "development": int(len(X_dev)),
            "test": int(len(X_test)),
        },
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2)
    )

    trials_df = pd.DataFrame([
        {
            "trial_number": trial.number,
            "state": trial.state.name,
            "validation_average_precision": trial.value,
            **trial.params,
        }
        for trial in study.trials
    ])

    trials_df.to_csv(
        trials_path,
        index=False,
    )

    input_example = X_dev.head(5).copy()

    predictions_example = final_model.predict(
        input_example
    )

    signature = infer_signature(
        input_example,
        predictions_example,
    )

    with mlflow.start_run(
        run_name="best-lightgbm-model"
    ):

        mlflow.log_params({
            "algorithm": "LightGBM",
            "target_column": target,
            "n_trials": n_trials,
            "decision_threshold": decision_threshold,
            **{
                f"best_{key}": value
                for key, value in study.best_params.items()
            },
        })

        mlflow.log_metric(
            "best_validation_average_precision",
            float(study.best_value),
        )

        mlflow.log_metrics({
            f"test_{key}": value
            for key, value in test_metrics.items()
        })

        mlflow.log_artifact(str(metadata_path))
        mlflow.log_artifact(str(trials_path))

        mlflow.sklearn.log_model(
            sk_model=final_model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
        )

    results = {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "decision_threshold": float(decision_threshold),
        "best_validation_average_precision": float(
            study.best_value
        ),
        "test_metrics": test_metrics,
    }

    print(json.dumps(results, indent=2))

    return final_model, metadata


def main():

    parser = argparse.ArgumentParser(
        description="Train the Enterprise AutoML model."
    )

    parser.add_argument(
        "--data",
        default="data/sample.csv",
    )

    parser.add_argument(
        "--target",
        default="target",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--artifact-dir",
        default="artifacts",
    )

    parser.add_argument(
        "--tracking-uri",
        default=None,
    )

    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=DEFAULT_DECISION_THRESHOLD,
    )

    args = parser.parse_args()

    run_training(
        data_path=args.data,
        target=args.target,
        n_trials=args.trials,
        artifact_dir=args.artifact_dir,
        tracking_uri=args.tracking_uri,
        decision_threshold=args.decision_threshold,
    )


if __name__ == "__main__":
    main()
