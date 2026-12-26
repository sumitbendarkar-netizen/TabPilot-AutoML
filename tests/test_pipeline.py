import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from tabpilot.data import clean, load
from tabpilot.evaluate import at
from tabpilot.predict import score
from tabpilot.search import acquire, candidates, pipeline, space


def artifact(name):
    return json.loads(Path("results", name + ".json").read_text())


class DataChecks(unittest.TestCase):
    def test_corrupt_data_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.zip"
            path.write_bytes(b"wrong file")
            with self.assertRaises(ValueError):
                load(path)

    def test_future_information_and_placeholders(self):
        df = pd.read_csv("results/examples.csv").assign(
            duration=400, y=1, job="unknown"
        )
        cleaned = clean(df)
        self.assertNotIn("duration", cleaned)
        self.assertNotIn("y", cleaned)
        self.assertTrue(cleaned.job.isna().all())
        self.assertTrue(cleaned.pdays.isna().any())

    def test_each_family_handles_unseen_categories(self):
        df = pd.read_csv("results/examples.csv")
        train = pd.concat([df] * 40, ignore_index=True)
        rng = np.random.default_rng(235)
        train.age = rng.integers(25, 60, size=len(train))
        y = rng.integers(2, size=len(train))
        for cfg in candidates(42, 1):
            model = pipeline({**cfg, "keep": 100}, 42).fit(clean(train), y)
            result = score(df.assign(job="unseen"), model)
            self.assertTrue(result.score.between(0, 1).all())
            with self.assertRaises(ValueError):
                score(df, model, 1.5)

    def test_search_is_repeatable_and_never_revisits(self):
        pool = candidates(9, 5)
        self.assertEqual(pool, candidates(9, 5))
        v = space(pool)
        ids = list(range(6))
        scores = [0.61, 0.62, 0.63, 0.66, 0.60, 0.54]
        idx = acquire(v, ids, scores)
        self.assertNotIn(idx, ids)
        self.assertEqual(acquire(v, ids, scores), idx)

    def test_threshold_tie_and_zero_division(self):
        y = np.array([0, 1, 1])
        p = np.array([0.1, 0.1, 0.5])
        self.assertEqual(at(y, p, 0.5)["tp"], 1)
        self.assertEqual(at(y, p, 0.6)["f1"], 0)

    def test_experiment_integrity(self):
        r, t, g, m = map(artifact, ["run", "trials", "grid", "metrics"])
        self.assertEqual(len(g), 8)
        self.assertEqual(r["test"] + r["train"], m["rows"])
        self.assertEqual(len({trial["candidate"] for trial in t}), r["budget"])
        self.assertEqual(max(t, key=lambda trial: trial["auc"])["number"], r["trial"])
        for trial in g + t:
            self.assertAlmostEqual(trial["auc"], np.mean(trial["folds"]))
        for name in ["winner", "baseline"]:
            metrics = m[name]
            self.assertEqual(metrics["default"], metrics["thresholds"][50])
            for row in metrics["thresholds"]:
                self.assertEqual(row["tp"] + row["fn"], m["test_positive"])
                self.assertEqual(
                    sum(row[k] for k in ("tp", "fp", "tn", "fn")), r["test"]
                )
                self.assertAlmostEqual(
                    (row["tp"] + row["tn"]) / r["test"], row["accuracy"]
                )

    def test_optimizer_can_reconstruct_the_logged_search(self):
        run = artifact("run")
        if run.get("mode") == "replay":
            self.skipTest("Reference already uses replay mode")
        vectors = space(candidates(run["seed"]))
        ids, scores = [], []
        for trial in artifact("trials"):
            idx = acquire(vectors, ids, scores)
            self.assertEqual(idx, trial["candidate"])
            ids.append(idx)
            scores.append(trial["auc"])

    def test_scenarios(self):
        demo = artifact("scenarios")
        self.assertEqual(
            np.prod([len(x) for x in demo["fields"].values()]), len(demo["scores"])
        )
        self.assertTrue(all(0 <= score <= 1 for score in demo["scores"]))
