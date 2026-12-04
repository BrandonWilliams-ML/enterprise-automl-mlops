import pandas as pd

from automl_platform.pipeline import build_pipeline


def test_pipeline_handles_numeric_categorical_and_missing_values():

    X = pd.DataFrame({
        "amount": [1.0, None, 3.0, 4.0, 5.0, 6.0],
        "channel": [
            "web",
            "store",
            None,
            "web",
            "store",
            "web",
        ],
    })

    y = [0, 1, 0, 1, 0, 1]

    model = build_pipeline(
        X,
        {
            "n_estimators": 10,
            "verbosity": -1,
        },
    )

    model.fit(X, y)

    probabilities = model.predict_proba(
        pd.DataFrame({
            "amount": [2.0],
            "channel": ["new"],
        })
    )

    assert probabilities.shape == (1, 2)
