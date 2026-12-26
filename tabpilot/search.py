"""A finite-space Bayesian optimizer for mixed, conditional pipelines."""

import numpy as np
from scipy.special import ndtr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from .data import CAT, NUM

FAMILIES = ("Logistic regression", "Extra trees", "Histogram boosting")
MANUAL = dict(
    family=FAMILIES[0],
    numeric="median",
    category="most_frequent",
    scale="standard",
    keep=100,
    rare=20,
    C=1.0,
)
GRID = {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]}


def pipeline(spec, seed):
    scale = {
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "none": "passthrough",
    }[spec["scale"]]
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy=spec["numeric"], add_indicator=True)),
            ("scale", scale),
        ]
    )
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy=spec["category"], fill_value="missing")),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=spec["rare"],
                ),
            ),
        ]
    )
    prep = ColumnTransformer([("num", numeric, NUM), ("cat", cat, CAT)])
    keep = spec["keep"]
    selection = (
        SelectPercentile(f_classif, percentile=keep) if keep < 100 else "passthrough"
    )
    family = spec["family"]
    if family == FAMILIES[0]:
        model = LogisticRegression(
            C=spec["C"],
            solver="liblinear",
            max_iter=600,
            random_state=seed,
            class_weight=spec.get("class_weight"),
        )
    elif family == FAMILIES[1]:
        model = ExtraTreesClassifier(
            n_estimators=80,
            min_samples_leaf=spec["leaf"],
            max_depth=spec["depth"],
            max_features=spec["features"],
            random_state=seed,
            n_jobs=1,
        )
    elif family == FAMILIES[2]:
        model = HistGradientBoostingClassifier(
            learning_rate=spec["rate"],
            max_iter=spec["rounds"],
            max_leaf_nodes=spec["nodes"],
            min_samples_leaf=spec["leaf"],
            l2_regularization=spec["l2"],
            early_stopping=False,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown family {family}")
    return Pipeline([("prep", prep), ("select", selection), ("model", model)])


def candidates(seed, count=180):
    # Interleave families for a balanced warm start. Strings use one-hot distance.
    rng = np.random.default_rng(seed)

    def pick(*options):
        return options[rng.integers(len(options))]

    pool = []
    for i in range(count * len(FAMILIES)):
        family = FAMILIES[i % 3]
        while True:
            common = dict(
                family=family,
                numeric=pick("median", "mean"),
                category=pick("constant", "most_frequent"),
                scale=pick("standard", "robust", "none"),
                keep=pick(55, 75, 90, 100),
                rare=pick(5, 20, 75),
            )
            if family == FAMILIES[0]:
                specific = dict(C=round(10 ** rng.uniform(-2.5, 1.3), 5))
            elif family == FAMILIES[1]:
                specific = dict(
                    leaf=pick(2, 5, 10, 20),
                    depth=pick(10, 15, 22, 30),
                    features=pick(0.3, 0.5, 0.8),
                )
            else:
                specific = dict(
                    leaf=pick(15, 30, 60, 100),
                    nodes=pick(7, 15, 23, 31),
                    rounds=pick(60, 90, 120, 150),
                    rate=pick(0.04, 0.06, 0.09, 0.12),
                    l2=pick(0.1, 1.0, 5.0, 10.0),
                )
            spec = {**common, **specific}
            if spec not in pool:
                break
        pool.append(spec)
    return pool


def space(pool):
    rows = [{**s, "C": np.log10(s["C"])} if "C" in s else s for s in pool]
    return MinMaxScaler().fit_transform(
        DictVectorizer(sparse=False).fit_transform(rows)
    )


def acquire(vectors, ids, scores):
    """Maximize expected improvement over the best observed mean CV AUC."""
    if len(ids) < 6:
        return len(ids)
    gp = GaussianProcessRegressor(
        kernel=Matern(length_scale=2.5, nu=2.5) + WhiteKernel(0.005),
        optimizer=None,
        normalize_y=True,
    )
    gp.fit(vectors[ids], scores)
    mu, sigma = gp.predict(vectors, return_std=True)
    gain = mu - max(scores) - 0.0001
    z = gain / np.maximum(sigma, 1e-12)
    ei = gain * ndtr(z) + sigma * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    ei[ids] = -np.inf
    return int(ei.argmax())
