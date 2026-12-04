
import json

import numpy as np
import pytest

from fastapi.testclient import TestClient

import automl_platform.api as api


class DummyModel:
    def predict_proba(self, frame):
        return np.array([
            [0.2, 0.8]
        ])


@pytest.fixture
def client(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"

    model_path.write_bytes(b"placeholder")

    metadata_path.write_text(
        json.dumps({
            "model_version": "test-v1",
            "feature_names": ["x", "z"],
            "n_features": 2,
            "target_column": "target",
            "decision_threshold": 0.7,
        })
    )

    log_path = (
        tmp_path / "logs" / "predictions.jsonl"
    )

    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    monkeypatch.setattr(api, "METADATA_PATH", metadata_path)
    monkeypatch.setattr(api, "LOG_PATH", log_path)
    monkeypatch.setattr(
        api.joblib,
        "load",
        lambda path: DummyModel(),
    )

    with TestClient(api.app) as test_client:
        yield test_client, log_path


def test_prediction_uses_metadata_threshold_and_logs(client):
    test_client, log_path = client

    response = test_client.post(
        "/predict",
        json={
            "features": {
                "x": 1,
                "z": 2,
            }
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1
    assert result["probability"] == pytest.approx(0.8)
    assert result["threshold"] == 0.7
    assert result["model_version"] == "test-v1"

    assert log_path.exists()

    log_entries = [
        json.loads(line)
        for line in log_path.read_text().splitlines()
    ]

    assert len(log_entries) == 1

    logged_prediction = log_entries[0]

    assert logged_prediction["prediction"] == 1
    assert logged_prediction["probability"] == pytest.approx(0.8)
    assert logged_prediction["decision_threshold"] == 0.7
    assert logged_prediction["model_version"] == "test-v1"


def test_missing_feature_rejected(client):
    test_client, _ = client

    response = test_client.post(
        "/predict",
        json={
            "features": {
                "x": 1,
            }
        },
    )

    assert response.status_code == 422

    assert response.json()["detail"] == {
        "missing_features": ["z"],
        "unexpected_features": [],
    }


def test_unexpected_feature_rejected(client):
    test_client, _ = client

    response = test_client.post(
        "/predict",
        json={
            "features": {
                "x": 1,
                "z": 2,
                "unexpected": 3,
            }
        },
    )

    assert response.status_code == 422

    assert response.json()["detail"] == {
        "missing_features": [],
        "unexpected_features": ["unexpected"],
    }


@pytest.mark.parametrize(
    "invalid_value",
    [
        "not-a-number",
        True,
        False,
        None,
    ],
    ids=[
        "string",
        "boolean-true",
        "boolean-false",
        "null",
    ],
)
def test_invalid_numeric_feature_rejected(client, invalid_value):
    test_client, _ = client

    response = test_client.post(
        "/predict",
        json={
            "features": {
                "x": invalid_value,
                "z": 2,
            }
        },
    )

    assert response.status_code == 422

    assert response.json()["detail"] == {
        "invalid_features": {
            "x": "Must be a numeric value.",
        }
    }


@pytest.mark.parametrize(
    "invalid_value",
    [
        "NaN",
        "Infinity",
        "-Infinity",
    ],
    ids=[
        "nan",
        "positive-infinity",
        "negative-infinity",
    ],
)
def test_non_finite_feature_rejected(client, invalid_value):
    test_client, _ = client

    response = test_client.post(
        "/predict",
        content=json.dumps({
            "features": {
                "x": invalid_value,
                "z": 2,
            }
        }),
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422

    assert response.json()["detail"] == {
        "invalid_features": {
            "x": "Must be a numeric value.",
        }
    }


def test_model_not_loaded_returns_503(client):
    test_client, _ = client

    del api.app.state.model

    response = test_client.post(
        "/predict",
        json={
            "features": {
                "x": 1,
                "z": 2,
            }
        },
    )

    assert response.status_code == 503
