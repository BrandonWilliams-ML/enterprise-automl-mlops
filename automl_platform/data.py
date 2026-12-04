from pathlib import Path

import pandas as pd


def load_dataset(
    path: str | Path,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV and validate the binary supervised-learning contract."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)

    if frame.empty:
        raise ValueError("Dataset is empty.")

    if frame.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")

    if target_column not in frame.columns:
        raise ValueError(
            f"Target column '{target_column}' not found. "
            f"Available columns: {list(frame.columns)}"
        )

    y = frame.pop(target_column)

    if y.isna().any():
        raise ValueError("Target column contains missing values.")

    if y.nunique() < 2:
        raise ValueError("Target must contain at least two classes.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(
            "This implementation supports binary targets encoded as 0 and 1."
        )

    if frame.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature.")

    return frame, y.astype(int)
