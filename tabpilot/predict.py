"""Score arbitrary rows with a locally trained, trusted model."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import clean


def score(frame, model, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Use a threshold from 0 to 1")
    scores = model.predict_proba(clean(frame))[:, 1]
    return pd.DataFrame({"score": scores, "predicted_yes": scores >= threshold})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--model", type=Path, default=Path("results/winner.joblib"))
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()
    print(
        score(pd.read_csv(args.csv), joblib.load(args.model), args.threshold).to_csv(
            index=False
        ),
        end="",
    )
