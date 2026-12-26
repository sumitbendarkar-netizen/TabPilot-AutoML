"""Fetch and verify the exact UCI archive. Never extract untrusted paths."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SHA = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
NUM = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
CAT = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]


def clean(frame):
    X = frame[NUM + CAT].copy()
    X[CAT] = X[CAT].mask(X[CAT].eq("unknown"))
    X["pdays"] = X.pdays.replace(999, np.nan)
    return X


def load(path=Path("data/bank.zip")):
    if path.exists():
        buf = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            buf = response.read()
    if sha256(buf).hexdigest() != SHA:
        raise ValueError(
            "Unexpected UCI archive checksum. Inspect the source before proceeding."
        )
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        path.write_bytes(buf)
    with (
        ZipFile(BytesIO(buf)) as outer,
        ZipFile(BytesIO(outer.read("bank-additional.zip"))) as inner,
    ):
        raw = pd.read_csv(
            inner.open("bank-additional/bank-additional-full.csv"), sep=";"
        )
    if len(raw) != 41188 or set(raw.y) != {"no", "yes"}:
        raise ValueError("UCI schema mismatch")
    retained = raw.drop_duplicates().reset_index(drop=True)
    return clean(retained), retained.y.eq("yes").astype(int).to_numpy()
