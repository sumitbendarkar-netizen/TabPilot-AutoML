# TabPilot AutoML

**Can a bank identify likely term deposit subscribers before a marketing call?** TabPilot searches 30 scikit-learn pipelines, compares the selected model with a hand-designed GridSearchCV baseline and shows how a decision cutoff changes the number of people a campaign would contact.

[**Open the interactive demo**](https://sumitbendarkar-netizen.github.io/TabPilot-AutoML/) · [Project guide (PDF)](docs/TabPilot-Guide.pdf) · [Trial log](results/trials.json) · [Recorded results](results/metrics.json)

[![Reproduce benchmark](https://github.com/sumitbendarkar-netizen/TabPilot-AutoML/actions/workflows/reproduce.yml/badge.svg)](https://github.com/sumitbendarkar-netizen/TabPilot-AutoML/actions/workflows/reproduce.yml)
[![Publish dashboard](https://github.com/sumitbendarkar-netizen/TabPilot-AutoML/actions/workflows/pages.yml/badge.svg)](https://github.com/sumitbendarkar-netizen/TabPilot-AutoML/actions/workflows/pages.yml)

[![TabPilot dashboard with the held-out ROC curves, model comparison and feature importance](docs/dashboard.png)](https://sumitbendarkar-netizen.github.io/TabPilot-AutoML/)

## What the experiment found

The selected **histogram gradient boosting** pipeline ranked subscribers above non-subscribers more reliably than logistic regression. At the default cutoff it also missed 701 of 928 actual subscribers. The business question is how many missed opportunities justify an extra call.

| Held-out metric | GridSearchCV logistic regression | Bayesian AutoML |
|---|---:|---:|
| ROC-AUC | 0.7992 | **0.8148** |
| Average precision | 0.4448 | **0.4937** |
| Accuracy at 0.50 | 82.98% | **89.98%** |
| Precision at 0.50 | 35.81% | **64.67%** |
| Recall at 0.50 | **64.44%** | 24.46% |
| F1 at 0.50 | **0.4604** | 0.3550 |
| Training-selected F1 cutoff | 0.69 | 0.23 |
| Test F1 at that cutoff | 0.4937 | **0.5284** |
| Test recall at that cutoff | 52.48% | **59.16%** |
| Test accuracy at that cutoff | 87.87% | **88.10%** |

- **Class imbalance matters.** Always predicting “no” achieves 88.73% test accuracy and zero subscriber recall. Class weighting in the logistic baseline also changes what a 0.50 cutoff means. Compare ranking metrics first.
- **The cutoff changes the workload.** For AutoML, reducing the cutoff from 0.50 to 0.23 flags 1,150 people instead of 351. This identifies 322 additional subscribers and creates 477 additional false positives. These figures describe historical outcomes. They do not establish incremental sales.
- **Uncertainty.** The held-out ROC-AUC difference is +0.0156. The paired 95% percentile interval from 1,000 resamples is +0.0081 to +0.0230. It conditions on these fitted models and assumes independent rows. It excludes uncertainty from repeating training and model selection.
- **Profile overlap.** Dropping duration can leave identical inputs. On the 7,610 holdout profiles absent from training, ROC-AUC was 0.8183 vs 0.8019 for the baseline.

## Try it in a minute

1. Open [Overview](https://sumitbendarkar-netizen.github.io/TabPilot-AutoML/). Switch from ROC to PR to inspect precision at different recall levels. Select **View all** for all 19 permutation importances.
2. Click **Try a prediction**. Keep the default April profile and change **Previous campaign** from Successful to No history. The score moves from 34.93% to 11.03% and crosses the 0.23 cutoff. The control updates the previous outcome, contact count and days since contact together.
3. Inspect [trial 28 in Experiments](https://sumitbendarkar-netizen.github.io/TabPilot-AutoML/#trials). Select any row for fold scores and settings, or export the record as JSON.
4. In [Threshold lab](https://sumitbendarkar-netizen.github.io/TabPilot-AutoML/#threshold), switch between the training F1 cutoff and 0.50. Compare false positives and missed subscribers. A new threshold discovered on the test set needs fresh validation.

The static demo embeds aggregate metrics and 2,880 precomputed scores from the fitted classifier for synthetic profiles. Every combination has a real model score. It performs a local lookup, sends no profile to a server and supports a finite set of inputs. The Python CLI accepts new rows.

## Data and experimental design

| Stage | Implementation |
|---|---|
| Data | UCI Bank Marketing, `bank-additional-full.csv`, May 2008 to November 2010. The download is checked against the SHA-256 in [data.py](tabpilot/data.py). |
| Cleaning | Remove 12 exact duplicate rows from 41,188 before splitting. Keep 41,176 records with 4,639 positives. Map `unknown` to missing and the `pdays=999` sentinel to missing with a numeric missingness indicator. |
| Prediction time | Remove call duration because it becomes known after the call. Assume the day, channel, current attempt number and economic indicators are available before dialing. |
| Evaluation | Seed 42. Stratified 80/20 split into 32,940 development and 8,236 test rows. Both searches use the same three shuffled stratified folds. All imputers, encoders, scalers and feature selectors fit inside each training fold. |
| Baseline | Median imputation, standard scaling, modal category imputation, one-hot encoding with minimum frequency 20 and logistic regression. GridSearchCV crosses C in {0.01, 0.1, 1, 10} with {uniform, balanced} class weights. C=0.1 and balanced weights won with mean CV AUC 0.7901. |
| Scoring | Choose the highest mean CV ROC-AUC. For each selected specification, obtain out-of-fold training scores, scan cutoffs 0.01 through 0.99 for maximum F1 and evaluate both fixed operating points on the holdout. |
| Interpretation | Shuffle one raw test feature at a time for three repeats. The mean decrease in ROC-AUC quantifies model reliance. Correlation can redistribute importance. |

### How the Bayesian search works

1. Generate 180 unique configurations per family with a fixed seed. Encode the 540 conditional parameter dictionaries with `DictVectorizer` and min-max normalization. Use log10 for C.
2. Try two pipelines per family. Fit a Gaussian process with a Matérn kernel and a small white noise term to the observed mean CV scores.
3. For each untried point calculate expected improvement above the best mean score plus 0.0001. Evaluate the maximum, update the observations and repeat until the 30-trial budget is spent. The optimizer sees training folds only.
4. Refit trial 28 with all 32,940 development rows. It used median and modal imputation, standard scaling, minimum frequency 20 and all 57 encoded features. Histogram boosting used 90 rounds, 31 maximum leaves, minimum 60 samples per leaf, learning rate 0.06 and L2 penalty 10.

| Search dimension | Choices |
|---|---|
| Missing values | Numeric mean or median, most frequent category or explicit missing label |
| Scaling | Standard, robust or passthrough |
| One-hot encoding | Group categories with fewer than 5, 20 or 75 observations. Ignore unseen values. |
| Feature selection | Retain 55%, 75% or 90% using univariate ANOVA F scores, or keep all features |
| Logistic regression | Log-uniform C from 10^-2.5 to 10^1.3 |
| Extra trees | 80 trees, varying maximum depth, leaf size and feature fraction |
| Histogram boosting | Vary rounds, leaf size, leaf count, learning rate and L2 penalty |

**Compute budget.** Sequential fitting with native thread pools limited to one. The recorded search and refit took 123.0 seconds for 90 CV fits and one refit. The grid took 8.9 seconds for 24 CV fits and one refit. These timings exclude final evaluation. Search spaces and budgets differ, so this experiment compares the two complete approaches. It cannot isolate the benefit of Bayesian acquisition over a budget-matched random search.

## Reproduce the run

Use Python 3.12. The first training run requires network access to UCI. You can cache the verified archive at `data/bank.zip`.

```bash
git clone https://github.com/sumitbendarkar-netizen/TabPilot-AutoML.git
cd TabPilot-AutoML
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Refit all 30 logged configurations plus the 8-point grid.
python -m tabpilot.train --replay results --out replay

# Run a fresh adaptive search with a fixed seed and separate outputs.
python -m tabpilot.train --seed 42 --trials 30 --out replay/fresh

# Score the three example rows with your own locally trained model.
python -m tabpilot.predict results/examples.csv --model replay/winner.joblib --threshold 0.23

# Build a single offline HTML file from the published metrics.
python web/build.py
```

Open `site/index.html` directly. To visualize a fresh search use `python web/build.py --results replay/fresh`. To try a smaller run, set `--trials 6` for the initial sample or `--trials 9` for three guided decisions. Use an explicit `--out` directory to keep the checked-in reference intact.

**Why replay exists.** Small differences in numerical solvers across machines can change an observation and every acquisition that follows. A fresh CI search selected a different pipeline. Replay reads only the seed, budget and candidate specifications from the log, then trains and scores them again from raw data. It recomputes the winner. A separate test reconstructs the acquisition order from recorded CV scores. Timings will vary.

### Docker and GitHub Actions

```bash
docker build -t tabpilot .
mkdir -p replay
docker run --rm -v "$PWD/replay:/app/replay" tabpilot
docker run --rm -v "$PWD/replay:/app/replay" tabpilot python -m tabpilot.train --seed 42 --trials 30 --out replay/fresh
```

[Reproduce benchmark](.github/workflows/reproduce.yml) builds Docker, runs the tests, refits logged candidates, checks the selected trial and ranking metrics, then uploads a model bundle for 30 days. Run it manually under **Actions → Reproduce benchmark → Run workflow**. [Publish dashboard](.github/workflows/pages.yml) builds the dashboard from committed results and exercises desktop and mobile interactions in Chrome before GitHub Pages deployment.

| File | Purpose |
|---|---|
| [search.py](tabpilot/search.py) | Pipeline factory and Gaussian process acquisition |
| [train.py](tabpilot/train.py) | Grid, adaptive search, replay and serialization |
| [evaluate.py](tabpilot/evaluate.py) | Curves, thresholds, overlap check, bootstrap and permutation importance |
| [examples.py](tabpilot/examples.py) · [predict.py](tabpilot/predict.py) | Synthetic scenario export and CSV inference |
| [run.json](results/run.json) · [grid.json](results/grid.json) · [trials.json](results/trials.json) | Provenance, timing, parameters and all fold scores |
| [examples.csv](results/examples.csv) | Example column names and values for batch scoring |

Models are saved as `winner.joblib` and `baseline.joblib` in the output directory. Only load model files from trusted sources. Joblib files can execute code during loading.

## Limits and responsible use

This is a retrospective research benchmark. The random split mixes time periods. Economic variables led the importance ranking, so future campaigns may behave differently. There are no reliable client IDs for group splitting. Historical contact decisions can introduce selection bias, and attributes such as age or marital status warrant fairness and compliance review. Before real use, test on later time periods, check when each indicator was published, assess calibration and subgroup performance, and choose a policy using measured costs and consent requirements.

**Data credit** — S. Moro, P. Rita and P. Cortez, [Bank Marketing](https://doi.org/10.24432/C5K306), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include deduplication, missing-value handling and exclusion of duration. The raw data is downloaded locally. Code is [MIT licensed](LICENSE). [Geist](web/Geist-LICENSE.txt) and [Lucide](web/Lucide-LICENSE.txt) retain their respective licenses.

Built by **Sumit Bendarkar**.
