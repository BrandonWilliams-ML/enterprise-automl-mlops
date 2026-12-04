import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)

from automl_platform.data import load_dataset
from automl_platform.pipeline import build_pipeline


MODEL_PARAMETER_KEYS = {
    "n_estimators",
    "learning_rate",
    "num_leaves",
    "max_depth",
    "min_child_samples",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "objective",
    "verbosity",
    "random_state",
    "n_jobs",
    "class_weight",
    "subsample_freq",
}


def validate_threshold(value):

    threshold = float(value)

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "Decision threshold must be between 0 and 1."
        )

    return threshold


def calculate_metrics(
    y_true,
    probabilities,
    threshold,
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),
        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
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


def leakage_audit(X, y):

    suspicious_tokens = (
        "target",
        "label",
        "outcome",
        "class",
        "diagnosis",
        "result",
    )

    suspicious_columns = [
        str(column)
        for column in X.columns
        if any(
            token in str(column).lower()
            for token in suspicious_tokens
        )
    ]

    duplicate_rows = int(
        X.duplicated().sum()
    )

    conflicting_groups = 0

    if duplicate_rows:

        combined = X.copy()
        combined["__target__"] = np.asarray(y)

        target_counts = combined.groupby(
            list(X.columns),
            dropna=False,
        )["__target__"].nunique()

        conflicting_groups = int(
            (target_counts > 1).sum()
        )

    return {
        "suspicious_feature_names": suspicious_columns,
        "duplicate_feature_rows": duplicate_rows,
        "feature_groups_with_conflicting_targets": conflicting_groups,
        "interpretation": (
            "Heuristic checks only. A clean result does not prove "
            "leakage is absent."
        ),
    }


def threshold_analysis(
    y_true,
    probabilities,
    selected_threshold,
):

    thresholds = sorted(
        set(
            np.round(
                np.arange(0.05, 1.00, 0.05),
                2,
            ).tolist()
        )
        | {round(float(selected_threshold), 4)}
    )

    rows = []

    y_array = np.asarray(y_true)

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_array,
            predictions,
            labels=[0, 1],
        ).ravel()

        rows.append({
            "threshold": float(threshold),

            "precision": float(
                precision_score(
                    y_array,
                    predictions,
                    zero_division=0,
                )
            ),

            "recall": float(
                recall_score(
                    y_array,
                    predictions,
                    zero_division=0,
                )
            ),

            "f1": float(
                f1_score(
                    y_array,
                    predictions,
                    zero_division=0,
                )
            ),

            "f2": float(
                fbeta_score(
                    y_array,
                    predictions,
                    beta=2,
                    zero_division=0,
                )
            ),

            "true_positive": int(tp),
            "false_positive": int(fp),
            "true_negative": int(tn),
            "false_negative": int(fn),

            "is_saved_operating_threshold": bool(
                np.isclose(
                    threshold,
                    selected_threshold,
                )
            ),
        })

    return pd.DataFrame(rows)


def save_plots(
    y,
    model_probabilities,
    baseline_probabilities,
    threshold,
    output,
):

    # ROC curve.
    fpr, tpr, _ = roc_curve(
        y,
        model_probabilities,
    )

    base_fpr, base_tpr, _ = roc_curve(
        y,
        baseline_probabilities,
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        fpr,
        tpr,
        label="LightGBM",
    )

    ax.plot(
        base_fpr,
        base_tpr,
        linestyle="--",
        label="Dummy baseline",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle=":",
        label="Chance",
    )

    ax.set(
        title="Out-of-fold ROC curve",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        output / "roc_curve.png",
        dpi=150,
    )

    plt.close(fig)

    # Precision-recall curve.
    precision, recall, _ = precision_recall_curve(
        y,
        model_probabilities,
    )

    base_precision, base_recall, _ = precision_recall_curve(
        y,
        baseline_probabilities,
    )

    prevalence = float(np.mean(y))

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        recall,
        precision,
        label="LightGBM",
    )

    ax.plot(
        base_recall,
        base_precision,
        linestyle="--",
        label="Dummy baseline",
    )

    ax.axhline(
        prevalence,
        linestyle=":",
        label=f"Positive prevalence ({prevalence:.3f})",
    )

    ax.set(
        title="Out-of-fold precision-recall curve",
        xlabel="Recall",
        ylabel="Precision",
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        output / "precision_recall_curve.png",
        dpi=150,
    )

    plt.close(fig)

    # Confusion matrix.
    matrix = confusion_matrix(
        y,
        model_probabilities >= threshold,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    image = ax.imshow(matrix)

    ax.set(
        title=f"Confusion matrix (threshold = {threshold:.2f})",
        xlabel="Predicted label",
        ylabel="True label",
        xticks=[0, 1],
        yticks=[0, 1],
    )

    for (row, column), value in np.ndenumerate(matrix):

        ax.text(
            column,
            row,
            str(value),
            ha="center",
            va="center",
        )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    fig.tight_layout()

    fig.savefig(
        output / "confusion_matrix.png",
        dpi=150,
    )

    plt.close(fig)


def run_evaluation(
    data_path="data/sample.csv",
    target="target",
    model_path="artifacts/model.joblib",
    output_dir="evaluation",
    folds=5,
    random_state=42,
    metadata_path=None,
    decision_threshold=None,
):

    if folds < 2:
        raise ValueError(
            "folds must be at least 2."
        )

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Saved model not found: {model_path}"
        )

    if metadata_path is None:
        metadata_path = (
            model_path.parent / "metadata.json"
        )

    metadata_path = Path(metadata_path)

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Model metadata not found: {metadata_path}"
        )

    metadata = json.loads(
        metadata_path.read_text()
    )

    if decision_threshold is not None:

        threshold_source = "explicit_argument"

    elif "decision_threshold" in metadata:

        threshold_source = "metadata"
        decision_threshold = metadata["decision_threshold"]

    else:

        threshold_source = "default"
        decision_threshold = 0.5

    threshold = validate_threshold(
        decision_threshold
    )

    X, y = load_dataset(
        data_path,
        target,
    )

    class_counts = y.value_counts()

    if class_counts.min() < folds:
        raise ValueError(
            "Each class must contain at least "
            f"{folds} observations."
        )

    saved_model = joblib.load(model_path)

    if (
        not hasattr(saved_model, "named_steps")
        or "model" not in saved_model.named_steps
    ):
        raise ValueError(
            "Expected a fitted sklearn Pipeline with a model step."
        )

    saved_estimator = saved_model.named_steps["model"]

    saved_params = saved_estimator.get_params()

    model_params = {
        key: saved_params[key]
        for key in MODEL_PARAMETER_KEYS
        if key in saved_params
    }

    cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=random_state,
    )

    candidate = build_pipeline(
        X,
        model_params,
    )

    candidate_probabilities = cross_val_predict(
        candidate,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    baseline = DummyClassifier(
        strategy="prior"
    )

    baseline_probabilities = cross_val_predict(
        baseline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    candidate_metrics = calculate_metrics(
        y,
        candidate_probabilities,
        threshold,
    )

    baseline_metrics = calculate_metrics(
        y,
        baseline_probabilities,
        threshold,
    )

    output = Path(output_dir)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions = pd.DataFrame({
        "row_index": X.index,
        "y_true": np.asarray(y),
        "candidate_probability": candidate_probabilities,
        "candidate_prediction": (
            candidate_probabilities >= threshold
        ).astype(int),
        "baseline_probability": baseline_probabilities,
    })

    predictions.to_csv(
        output / "out_of_fold_predictions.csv",
        index=False,
    )

    thresholds = threshold_analysis(
        y,
        candidate_probabilities,
        threshold,
    )

    thresholds.to_csv(
        output / "threshold_analysis.csv",
        index=False,
    )

    report = classification_report(
        y,
        candidate_probabilities >= threshold,
        labels=[0, 1],
        target_names=["class_0", "class_1"],
        output_dict=True,
        zero_division=0,
    )

    results = {
        "evaluation_type": (
            "stratified_out_of_fold_cross_validation"
        ),

        "folds": int(folds),
        "random_state": int(random_state),
        "threshold": threshold,
        "threshold_source": threshold_source,

        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),

        "class_counts": {
            str(key): int(value)
            for key, value in class_counts.items()
        },

        "candidate_model": (
            "LightGBM pipeline using parameters from saved model"
        ),

        "candidate_metrics": candidate_metrics,

        "dummy_prior_baseline_metrics": baseline_metrics,

        "classification_report_at_operating_threshold": report,

        "leakage_audit": leakage_audit(X, y),

        "caveats": [
            "These are cross-validated estimates on the supplied dataset, not external validation.",
            "Hyperparameters were selected before this evaluation. "
            "If the same dataset informed tuning, these CV results may be optimistic.",
            "Nested cross-validation is needed to estimate the complete tuning procedure.",
            "The heuristic leakage audit cannot establish that leakage is absent.",
            "This evaluation uses saved model hyperparameters but refits the pipeline in each fold.",
            "The threshold sweep is descriptive; it does not automatically select or deploy a new threshold.",
        ],
    }

    (output / "evaluation.json").write_text(
        json.dumps(results, indent=2)
    )

    save_plots(
        y,
        candidate_probabilities,
        baseline_probabilities,
        threshold,
        output,
    )

    # Feature importance from the final saved model.
    try:

        preprocessor = saved_model.named_steps["preprocessor"]
        estimator = saved_model.named_steps["model"]

        names = preprocessor.get_feature_names_out()
        importances = estimator.feature_importances_

        if len(names) == len(importances):

            importance_frame = pd.DataFrame({
                "feature": names,
                "importance": importances,
            }).sort_values(
                "importance",
                ascending=False,
            )

            importance_frame.to_csv(
                output / "feature_importance.csv",
                index=False,
            )

            top = importance_frame.head(20).sort_values(
                "importance"
            )

            fig, ax = plt.subplots(
                figsize=(8, max(4, 0.28 * len(top)))
            )

            ax.barh(
                top["feature"],
                top["importance"],
            )

            ax.set(
                title="Top feature importances",
                xlabel="Split importance",
            )

            fig.tight_layout()

            fig.savefig(
                output / "feature_importance.png",
                dpi=150,
            )

            plt.close(fig)

    except (AttributeError, ValueError):

        results["feature_importance_note"] = (
            "Feature names or importances were unavailable."
        )

        (output / "evaluation.json").write_text(
            json.dumps(results, indent=2)
        )

    summary = {
        "output_dir": str(output),
        "threshold": threshold,
        "candidate_metrics": candidate_metrics,
        "dummy_prior_baseline_metrics": baseline_metrics,
        "leakage_audit": results["leakage_audit"],
    }

    print(
        json.dumps(summary, indent=2)
    )

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Cross-validated model evaluation."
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
        "--model",
        default="artifacts/model.joblib",
    )

    parser.add_argument(
        "--metadata",
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        default="evaluation",
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    run_evaluation(
        data_path=args.data,
        target=args.target,
        model_path=args.model,
        output_dir=args.output_dir,
        folds=args.folds,
        random_state=args.random_state,
        metadata_path=args.metadata,
        decision_threshold=args.decision_threshold,
    )


if __name__ == "__main__":
    main()
