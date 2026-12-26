"""Evaluate two selected pipelines on untouched rows and export aggregate data."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from threadpoolctl import threadpool_limits

from .data import load
from .train import write


def at(y, prob, cut):
    positive = prob >= cut
    tp = int((positive & (y == 1)).sum())
    tn = int((~positive & (y == 0)).sum())
    fp = int(positive.sum()) - tp
    fn = int(y.sum()) - tp
    return dict(
        cut=cut,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        accuracy=(tp + tn) / len(y),
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
    )


def describe(y, prob, cut):
    fpr, tpr, _ = roc_curve(y, prob)
    precision, recall, _ = precision_recall_curve(y, prob)

    def curve(x, y):
        indices = np.linspace(0, len(x) - 1, min(300, len(x)), dtype=int)
        return np.column_stack([x, y])[indices].round(5).tolist()

    return dict(
        auc=roc_auc_score(y, prob),
        ap=average_precision_score(y, prob),
        roc=curve(fpr, tpr),
        pr=curve(recall, precision),
        default=at(y, prob, 0.5),
        tuned=at(y, prob, cut),
        thresholds=[at(y, prob, i / 100) for i in range(101)],
    )


def paired_interval(y, a, b, seed, repeats=1000):
    # Paired rows preserve dependence between both scores on the same clients.
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(repeats):
        idx = rng.integers(len(y), size=len(y))
        deltas.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def evaluate(out):
    run = json.loads((out / "run.json").read_text())
    seed = run["seed"]
    X, y = load()
    train, test, yt, ys = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    info = dict(
        rows=len(X),
        positive=int(y.sum()),
        test_positive=int(ys.sum()),
        inputs=len(X.columns),
        majority=float(1 - ys.mean()),
    )
    probs = {}
    for name in ["baseline", "winner"]:
        model = joblib.load(out / (name + ".joblib"))
        oof = cross_val_predict(
            model, train, yt, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        cut = max(range(1, 100), key=lambda i: at(yt, oof, i / 100)["f1"]) / 100
        prob = model.predict_proba(test)[:, 1]
        probs[name] = prob
        info[name] = describe(ys, prob, cut)
        print(
            name,
            info[name]["auc"],
            info[name]["default"],
            info[name]["tuned"],
            flush=True,
        )
        if name == "winner":
            info["features"] = model[:-1].get_feature_names_out().tolist()
            pi = permutation_importance(
                model,
                test,
                ys,
                scoring="roc_auc",
                random_state=seed,
                n_repeats=3,
                n_jobs=1,
            )
            info["importance"] = dict(
                sorted(
                    zip(test.columns, pi.importances_mean.tolist()), key=lambda p: -p[1]
                )
            )
    seen = pd.MultiIndex.from_frame(test).isin(pd.MultiIndex.from_frame(train))
    info["novel_profiles"] = {
        "n": int((~seen).sum()),
        **{k: roc_auc_score(ys[~seen], v[~seen]) for k, v in probs.items()},
    }
    info["delta_ci"] = paired_interval(ys, probs["winner"], probs["baseline"], seed)
    write(out / "metrics.json", info)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate(Path("results"))
