"""Create a finite, offline what-if demo from real estimator predictions."""

import itertools
from pathlib import Path

import joblib
import pandas as pd

from .data import clean
from .train import write

CONTEXT = [
    ("apr", -1.8, 93.075, -47.1, 1.405, 5099.1),
    ("may", 1.1, 93.994, -36.4, 4.857, 5191.0),
    ("jul", 1.4, 93.918, -42.7, 4.962, 5228.1),
    ("nov", -0.1, 93.2, -42.0, 4.076, 5195.8),
]
FIELDS = {
    "Economic context": [
        "April · 1.405%",
        "May · 4.857%",
        "July · 4.962%",
        "November · 4.076%",
    ],
    "Previous campaign": ["No history", "Unsuccessful", "Successful"],
    "Contact channel": ["Mobile", "Landline"],
    "Current attempt": [1, 2, 3, 5],
    "Age": [25, 32, 40, 48, 55, 63],
    "Occupation": ["Technician", "Management", "Student", "Retired", "Services"],
}


def example(context, history, channel, attempt, age, job):
    row = dict(
        age=age,
        job=job.lower(),
        marital="married",
        education="high.school",
        default="no",
        housing="yes",
        loan="no",
        contact=["cellular", "telephone"][channel],
        day_of_week="thu",
        campaign=attempt,
        pdays=[999, 999, 6][history],
        previous=[0, 1, 1][history],
        poutcome=["nonexistent", "failure", "success"][history],
    )
    row.update(
        zip(
            [
                "month",
                "emp.var.rate",
                "cons.price.idx",
                "cons.conf.idx",
                "euribor3m",
                "nr.employed",
            ],
            CONTEXT[context],
        )
    )
    return row


def export(out):
    rows = [
        example(*ids)
        for ids in itertools.product(
            range(4), range(3), range(2), *list(FIELDS.values())[3:]
        )
    ]
    frame = pd.DataFrame(rows)
    frame.iloc[[0, 480, 721]].to_csv(out / "examples.csv", index=False)
    scores = joblib.load(out / "winner.joblib").predict_proba(clean(frame))[:, 1]
    write(out / "scenarios.json", dict(fields=FIELDS, scores=scores.round(8).tolist()))


if __name__ == "__main__":
    export(Path("results"))
