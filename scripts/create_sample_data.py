from pathlib import Path
import pandas as pd
from sklearn.datasets import load_breast_cancer


def main():
    dataset = load_breast_cancer(as_frame=True)
    frame = dataset.data.copy()
    # sklearn's original target: 0=malignant, 1=benign. Convert to 1=malignant.
    frame["target"] = (dataset.target == 0).astype(int)
    Path("data").mkdir(exist_ok=True)
    frame.to_csv("data/sample.csv", index=False)
    print(f"Wrote data/sample.csv with {len(frame)} rows and {frame.shape[1]-1} features.")


if __name__ == "__main__":
    main()
