
import pandas as pd
import pytest

from automl_platform.data import load_dataset


@pytest.fixture
def valid_dataset(tmp_path):
    """Create a small valid binary classification dataset."""

    frame = pd.DataFrame({
        "feature_a": [1.2, 2.4, 3.6, 4.8],
        "feature_b": [10, 20, 30, 40],
        "target": [0, 1, 0, 1],
    })

    path = tmp_path / "valid_dataset.csv"
    frame.to_csv(path, index=False)

    return path


def test_load_dataset_returns_features_and_target(valid_dataset):
    X, y = load_dataset(valid_dataset, "target")

    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)

    assert list(X.columns) == ["feature_a", "feature_b"]
    assert y.name == "target"

    assert X.shape == (4, 2)
    assert y.tolist() == [0, 1, 0, 1]


def test_load_dataset_preserves_feature_values(valid_dataset):
    X, y = load_dataset(valid_dataset, "target")

    assert X["feature_a"].tolist() == [1.2, 2.4, 3.6, 4.8]
    assert X["feature_b"].tolist() == [10, 20, 30, 40]
    assert y.dtype == "int64"


def test_missing_file_raises_file_not_found(tmp_path):
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(
        FileNotFoundError,
        match="Dataset not found",
    ):
        load_dataset(missing_path, "target")


def test_empty_dataset_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"

    # A header-only CSV produces an empty DataFrame.
    path.write_text("feature_a,target\n")

    with pytest.raises(
        ValueError,
        match="Dataset is empty",
    ):
        load_dataset(path, "target")


def test_missing_target_column_is_rejected(tmp_path):
    path = tmp_path / "missing_target.csv"

    pd.DataFrame({
        "feature_a": [1, 2, 3],
        "feature_b": [4, 5, 6],
    }).to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="Target column 'target' not found",
    ):
        load_dataset(path, "target")


def test_missing_target_values_are_rejected(tmp_path):
    path = tmp_path / "missing_values.csv"

    pd.DataFrame({
        "feature_a": [1, 2, 3],
        "target": [0, None, 1],
    }).to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="Target column contains missing values",
    ):
        load_dataset(path, "target")


def test_single_class_target_is_rejected(tmp_path):
    path = tmp_path / "single_class.csv"

    pd.DataFrame({
        "feature_a": [1, 2, 3],
        "target": [1, 1, 1],
    }).to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="Target must contain at least two classes",
    ):
        load_dataset(path, "target")


@pytest.mark.parametrize(
    "target_values",
    [
        [0, 1, 2],
        [1, 2, 3],
        ["no", "yes", "no"],
    ],
)
def test_non_binary_target_is_rejected(
    tmp_path,
    target_values,
):
    path = tmp_path / "invalid_target.csv"

    pd.DataFrame({
        "feature_a": [1, 2, 3],
        "target": target_values,
    }).to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="binary targets encoded as 0 and 1",
    ):
        load_dataset(path, "target")


def test_dataset_without_features_is_rejected(tmp_path):
    path = tmp_path / "target_only.csv"

    pd.DataFrame({
        "target": [0, 1, 0, 1],
    }).to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="at least one feature",
    ):
        load_dataset(path, "target")


def test_target_is_removed_from_features(valid_dataset):
    X, y = load_dataset(valid_dataset, "target")

    assert "target" not in X.columns
    assert y.name == "target"
