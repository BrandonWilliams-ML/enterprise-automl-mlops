import json

import joblib
import pandas as pd

from sklearn.datasets import make_classification

from automl_platform.evaluate import run_evaluation
from automl_platform.pipeline import build_pipeline


def test_evaluation_writes_artifacts_and_uses_metadata_threshold(tmp_path):

    X_array, y_array = make_classification(
        n_samples=90,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=17,
    )

    X = pd.DataFrame(
        X_array,
        columns=[
            f"feature_{i}"
            for i in range(X_array.shape[1])
        ],
    )

    frame = X.copy()
    frame["target"] = y_array

    data_path = tmp_path / "sample.csv"

    frame.to_csv(
        data_path,
        index=False,
    )

    model = build_pipeline(
        X,
        {
            "n_estimators": 10,
            "verbosity": -1,
            "n_jobs": 1,
        },
    )

    model.fit(X, y_array)

    model_path = tmp_path / "model.joblib"

    joblib.dump(
        model,
        model_path,
    )

    metadata_path = tmp_path / "metadata.json"

    metadata_path.write_text(
        json.dumps({
            "decision_threshold": 0.63,
        })
    )

    output = tmp_path / "evaluation"

    result = run_evaluation(
        data_path=data_path,
        target="target",
        model_path=model_path,
        metadata_path=metadata_path,
        output_dir=output,
        folds=3,
        random_state=9,
    )

    assert result["threshold"] == 0.63
    assert result["threshold_source"] == "metadata"

    assert (
        output / "evaluation.json"
    ).is_file()

    assert (
        output / "out_of_fold_predictions.csv"
    ).is_file()

    assert (
        output / "threshold_analysis.csv"
    ).is_file()

    assert (
        output / "roc_curve.png"
    ).is_file()

    assert (
        output / "precision_recall_curve.png"
    ).is_file()

    assert (
        output / "confusion_matrix.png"
    ).is_file()

    saved = json.loads(
        (output / "evaluation.json").read_text()
    )

    assert saved["threshold"] == 0.63
    assert "f2" in saved["candidate_metrics"]
