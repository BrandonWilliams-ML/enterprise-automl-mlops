
import json
import math
import os

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "artifacts/model.joblib")
)

METADATA_PATH = Path(
    os.getenv("METADATA_PATH", "artifacts/metadata.json")
)

LOG_PATH = Path(
    os.getenv("PREDICTION_LOG_PATH", "logs/predictions.jsonl")
)

_log_lock = Lock()


class PredictionRequest(BaseModel):
    features: dict[str, object] = Field(
        ...,
        description="Feature mapping matching the training schema.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Model artifact not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.is_file():
        raise RuntimeError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    metadata = json.loads(
        METADATA_PATH.read_text()
    )

    threshold = float(
        metadata.get("decision_threshold", 0.5)
    )

    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise RuntimeError(
            f"Invalid decision threshold: {threshold}"
        )

    app.state.model = model
    app.state.metadata = metadata
    app.state.decision_threshold = threshold

    yield


app = FastAPI(
    title="Enterprise AutoML Inference API",
    version="1.2.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
    }


@app.get("/model-info")
def model_info():

    if not hasattr(app.state, "metadata"):
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    metadata = app.state.metadata

    return {
        "model_version": metadata["model_version"],
        "n_features": metadata["n_features"],
        "target_column": metadata["target_column"],
        "decision_threshold": app.state.decision_threshold,
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    if not hasattr(app.state, "model"):
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    expected_features = app.state.metadata["feature_names"]

    supplied_features = set(request.features)

    missing = sorted(
        set(expected_features) - supplied_features
    )

    unexpected = sorted(
        supplied_features - set(expected_features)
    )

    if missing or unexpected:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "unexpected_features": unexpected,
            },
        )

    # Validate numeric types and finite values.
    invalid_values = {}

    for name in expected_features:
        value = request.features[name]

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            invalid_values[name] = (
                "Must be a numeric value."
            )
            continue

        if not math.isfinite(value):
            invalid_values[name] = (
                "Must be a finite number."
            )

    if invalid_values:
        raise HTTPException(
            status_code=422,
            detail={
                "invalid_features": invalid_values
            },
        )

    try:

        frame = pd.DataFrame(
            [
                {
                    name: float(request.features[name])
                    for name in expected_features
                }
            ],
            columns=expected_features,
        )

        probability = float(
            app.state.model.predict_proba(frame)[0, 1]
        )

    except (TypeError, ValueError) as exc:

        raise HTTPException(
            status_code=422,
            detail=f"Invalid feature values: {exc}",
        ) from exc

    threshold = app.state.decision_threshold

    prediction = int(
        probability >= threshold
    )

    record = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_version": app.state.metadata["model_version"],
        "probability": probability,
        "decision_threshold": threshold,
        "prediction": prediction,
    }

    LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with _log_lock, LOG_PATH.open(
        "a",
        encoding="utf-8",
    ) as log_file:

        log_file.write(
            json.dumps(record) + "\n"
        )

    return {
        "prediction": prediction,
        "probability": probability,
        "threshold": threshold,
        "model_version": app.state.metadata["model_version"],
    }
