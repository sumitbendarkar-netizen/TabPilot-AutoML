"""Fit the reference experiment. Only evaluate the holdout after model selection."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from threadpoolctl import threadpool_limits

from .data import SHA, load
from .search import GRID, MANUAL, acquire, candidates, pipeline, space


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run(out, seed, budget, replay=None):
    planned = None
    if replay:
        if replay.resolve() == out.resolve():
            raise ValueError("Use a different output directory for replay.")
        recorded = json.loads((replay / "run.json").read_text())
        planned = json.loads((replay / "trials.json").read_text())
        seed, budget = recorded["seed"], recorded["budget"]
        if len(planned) != budget or recorded["sha256"] != SHA:
            raise ValueError("Incomplete or incompatible reference experiment.")
    out.mkdir(exist_ok=True, parents=True)
    X, y = load()
    X, hold, y, target = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y))
    start = perf_counter()
    grid = GridSearchCV(
        pipeline(MANUAL, seed),
        GRID,
        cv=folds,
        scoring="roc_auc",
        n_jobs=1,
        error_score="raise",
        refit=True,
    )
    grid.fit(X, y)
    manual = []
    for i, params in enumerate(grid.cv_results_["params"]):
        spec = {**MANUAL, **{k.removeprefix("model__"): v for k, v in params.items()}}
        manual.append(
            dict(
                spec=spec,
                auc=grid.cv_results_["mean_test_score"][i],
                folds=[grid.cv_results_[f"split{j}_test_score"][i] for j in range(3)],
                seconds=round(3 * grid.cv_results_["mean_fit_time"][i], 3),
            )
        )
    baseline = manual[grid.best_index_]
    print("Best manual CV", baseline, flush=True)
    write(out / "grid.json", manual)
    grid_seconds = perf_counter() - start
    start = perf_counter()
    pool = candidates(seed)
    vectors = space(pool)
    trials, ids, scores = [], [], []
    for i in range(budget):
        t = perf_counter()
        idx = planned[i]["candidate"] if planned else acquire(vectors, ids, scores)
        if planned and (pool[idx] != planned[i]["spec"] or idx in ids):
            raise ValueError("Candidate pool has changed since the recorded search.")
        spec = pool[idx]
        aucs = cross_val_score(
            pipeline(spec, seed),
            X,
            y,
            cv=folds,
            scoring="roc_auc",
            n_jobs=1,
            error_score="raise",
        )
        ids.append(idx)
        scores.append(float(aucs.mean()))
        trial = dict(
            number=i + 1,
            candidate=idx,
            phase="Initial" if i < 6 else "Bayesian",
            spec=spec,
            auc=scores[-1],
            folds=aucs.tolist(),
            seconds=round(perf_counter() - t, 3),
        )
        trials.append(trial)
        write(out / "trials.json", trials)
        print(
            f"{i + 1:02} {spec['family']} {scores[-1]:.5f} {trial['seconds']}s",
            flush=True,
        )
    best = trials[np.argmax(scores)]
    print("Selected", best, flush=True)
    winner = pipeline(best["spec"], seed).fit(X, y)
    seconds = perf_counter() - start
    joblib.dump(winner, out / "winner.joblib", compress=3)
    joblib.dump(grid.best_estimator_, out / "baseline.joblib", compress=3)
    write(
        out / "run.json",
        dict(
            seed=seed,
            train=len(y),
            test=len(target),
            auc=best["auc"],
            trial=best["number"],
            budget=budget,
            pool=len(pool),
            seconds=round(seconds, 2),
            grid_seconds=round(grid_seconds, 2),
            sha256=SHA,
            mode="replay" if planned else "search",
        ),
    )
    from .evaluate import evaluate

    evaluate(out)
    from .examples import export

    export(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--trials", type=int, default=30, choices=range(6, 541), metavar="6..540"
    )
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument(
        "--replay",
        type=Path,
        help="Directory of recorded trials. Reuse their seed and budget, refitting from raw data.",
    )
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.seed, args.trials, args.replay)
