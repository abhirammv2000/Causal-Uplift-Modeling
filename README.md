# Causal Uplift Modeling on the Criteo Incrementality Dataset

[![CI](https://github.com/abhirammv2000/Causal-Uplift-Modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/abhirammv2000/Causal-Uplift-Modeling/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Which customers should a campaign contact? Not the ones most likely to convert,
because many of them would convert anyway. The useful question is whose behavior
*changes* because they were contacted. This project answers it on the
[Criteo AI Lab](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)
incrementality benchmark, a randomized controlled trial with about 13.9M users.

> A response model ranks people by `P(convert)`. An uplift model ranks them by
> `P(convert | treated) - P(convert | not treated)`, the extra conversions the
> contact causes. Some people convert either way, and some react badly to being
> targeted. Only the uplift ranking separates them.

The code is a Python package, not a set of notebooks. It has four uplift
estimators behind one interface, uplift metrics written and tested from
scratch, a randomization balance check, an instrumental-variable estimate of
the effect on users who actually saw the ad, and a one-command experiment
runner. A small synthetic sample lets everything run right after a clone.

## Results on the full real dataset

All numbers below come from the real Criteo file (13,979,592 users). The four
models were trained on a 2M-row stratified subsample and scored on a held-out
test set, with LightGBM as the base learner.

| Model | Qini | AUUC | Uplift at 10% | Uplift at 30% |
|-------|:----:|:----:|:-------------:|:-------------:|
| S-learner | 0.0946 | 0.0963 | 0.0622 | 0.0307 |
| X-learner | 0.0792 | 0.0805 | 0.0613 | 0.0285 |
| T-learner | 0.0692 | 0.0704 | 0.0584 | 0.0271 |
| Class transformation | 0.0608 | 0.0623 | 0.0565 | 0.0246 |

Qini and AUUC are normalized so 0 is random targeting and 1 is a perfect
oracle. Higher is better for every column.

Bootstrapped 95% intervals for the S-learner (300 resamples) put Qini at 0.095
[0.082, 0.109] and uplift at 10% at 0.062 [0.054, 0.073], both well above zero.

A paired bootstrap scores every model on the same resamples
(`evaluation.compare_models_bootstrap`). It puts the S-learner ahead of the
X-learner (Qini difference 0.016, CI [0.004, 0.029]), the T-learner (0.025,
[0.012, 0.040]) and class transformation (0.034, [0.019, 0.048]). None of those
intervals contains zero. The X-learner gap is the narrowest, and the bootstrap
only resamples the test set, so it ignores the variation that comes from
retraining. I'd call the S-over-X ordering likely, not certain. These figures
are from one run with seed 42.

What it means for a campaign: being targeted raises the visit rate by only
+0.0103, from 3.82% to 4.85%, a 27% relative lift. The S-learner's top 10% of
users show an uplift of +0.062, about 6 times the average. Spending on that
decile instead of on everyone is where the model pays for itself.

<p align="center">
  <img src="reports/figures/qini.png" width="32%" alt="Qini curves"/>
  <img src="reports/figures/uplift.png" width="32%" alt="Uplift curves"/>
  <img src="reports/figures/calibration.png" width="32%" alt="Uplift calibration"/>
</p>

To reproduce: `python scripts/download_data.py`, then
`python scripts/run_experiment.py --use-raw --n-rows 2000000`. The repo also
ships a small synthetic sample with the same schema, so the notebooks, tests
and the default `run_experiment.py` run in seconds without the 290 MB download.
See [data/README.md](data/README.md). The real data is not redistributed.

## Why this is a causal problem

We never see both outcomes for the same person, only treated or not treated.
Criteo randomized the treatment, which makes three things possible:

- **Unbiased evaluation.** Ranking quality is measured against the real treated
  and control arms with Qini and uplift (AUUC) curves. Classification accuracy
  means nothing here.
- **Tested metrics.** `tests/test_evaluation.py` checks the properties that must
  hold: a perfect ranking beats random, a random ranking scores about 0 Qini,
  and ranking by the opposite of uplift scores below random.
- **Uncertainty and calibration.** Every headline metric has a bootstrap
  interval, and a calibration curve checks that predicted uplift matches
  realized uplift in each bin. That's a stronger claim than ranking users in
  the right order.

Because Criteo is a randomized trial, this is heterogeneous treatment-effect
estimation, not removing confounding from observational data. The X-learner and
class-transformation models still carry the propensity handling the
observational case needs (assignment here is about 85/15), so the same code
carries over.

### Randomization check

On the full real data, all 12 features are balanced between the treated and
control groups. The largest standardized mean difference is 0.049 (feature
`f3`), under the usual 0.1 threshold. No control user was ever exposed to the
ad. Run it with:

```bash
python scripts/check_balance.py            # synthetic sample
python scripts/check_balance.py --use-raw  # full real data
```

### From the effect of targeting to the effect on people who saw the ad

Being targeted is not the same as seeing the ad. Every uplift number above is
**intent-to-treat (ITT)**: the effect of being targeted, diluted by everyone who
was targeted but never shown an ad. Randomized assignment can serve as an
instrument for exposure, and the Wald estimator then recovers the **complier
average causal effect (CACE)**, the effect on the users the ad actually reached:

```
CACE = ITT on the outcome / ITT on exposure
```

On the full real data (`visit`):

| | Value |
|---|---|
| Share of targeted users who saw the ad (first stage) | 0.036 |
| ITT, effect of being targeted | +0.0103 |
| CACE, effect on users who saw the ad | +0.287, 95% CI [0.281, 0.296] |

Only 3.6% of targeted users saw an ad, so the effect on them is about 28 times
the ITT. The estimate rests on one assumption the data can't test: being
targeted changes visits only through seeing the ad. It is the one
quasi-experimental method this dataset supports, because non-compliance is
one-sided (no control user is ever exposed). The code is `src/uplift/iv.py`,
tested in `tests/test_iv.py`:

```bash
python scripts/estimate_cace.py            # synthetic sample
python scripts/estimate_cace.py --use-raw  # full real data
```

The synthetic sample was built with a much higher exposure rate (0.35) and a
stronger effect, so its CACE is very different. Don't quote it as a result.

## Methods

Four estimators from the standard uplift families, all behind one
`fit(X, y, t)` then `predict_uplift(X)` interface (`src/uplift/models.py`):

| Estimator | Idea | Notes |
|-----------|------|-------|
| S-learner | One model on `[X, t]`; uplift = `mu(x,1) - mu(x,0)` | Simple, strong baseline |
| T-learner | Separate treated and control outcome models | Clean, can overfit small arms |
| X-learner | Impute per-unit effects, regress them, blend by propensity | Handles treatment imbalance well (Künzel et al. 2019) |
| Class transformation | Revert the label so one classifier learns uplift directly | Inverse-propensity reweighted for the 85/15 split (Jaśkowski & Jaroszewicz 2012) |

Base learners are pluggable: LightGBM, XGBoost, histogram GBDT, or
logistic/linear regression.

**Evaluation** (`src/uplift/evaluation.py`, all written from scratch): Qini curve
and coefficient, uplift/AUUC curve and score, uplift at k, and weighted-average
uplift.

## Repository layout

```
src/uplift/            Installable package
  config.py            Paths, dataset schema, ExperimentConfig
  data.py              Download, load, stratified sample, uplift-aware split
  models.py            S-, T-, X-learner and class transformation
  evaluation.py        Qini, AUUC, uplift at k, bootstrap CIs, calibration
  balance.py           Standardized mean differences between arms
  business.py          Profit curves, ROI, best targeting depth
  iv.py                CACE / LATE with the Wald estimator
  pipeline.py          Load, split, fit and evaluate in one call
scripts/
  download_data.py     Fetch the full Criteo file (about 290 MB)
  make_sample.py       Build the committed synthetic sample
  run_experiment.py    Train all models, write reports/metrics.csv and figures
  check_balance.py     Randomization balance and exposure check
  estimate_cace.py     ITT and CACE, the effect on users who saw the ad
app/
  streamlit_app.py     Targeting and ROI explorer over the trained models
notebooks/             EDA, the end-to-end analysis, and the business case
tests/                 pytest suite for metrics, models, balance, IV and the pipeline
data/sample/           Small synthetic parquet sample so the repo runs right away
reports/figures/       Qini, uplift and calibration curves from the real data
```

## Quickstart

```bash
pip install -r requirements.txt        # see docs/INSTALL.md for a note on causalml

python scripts/make_sample.py          # build data/sample
python scripts/run_experiment.py       # train 4 models, write reports/metrics.csv and figures
pytest -q                              # run the tests
```

Run on the full dataset:

```bash
python scripts/download_data.py
python scripts/run_experiment.py --use-raw --n-rows 2000000 --base-learner lgbm
```

Open the targeting and ROI explorer:

```bash
pip install streamlit
streamlit run app/streamlit_app.py     # set value and cost, see the profit curve and best depth
```

Use the package directly:

```python
from uplift import data, pipeline
from uplift.config import ExperimentConfig

df = data.load_sample()
result = pipeline.run_experiment(df, ExperimentConfig(outcome="visit"))
print(result.metrics)          # ranked metrics table
print(result.ate)              # observed average treatment effect
```

## Notebooks

Three notebooks, all run against the `uplift` package and the committed sample
with their outputs saved. They use the synthetic sample, so their numbers are
not the real results above.

0. [End-to-end analysis](notebooks/00_flagship_uplift_analysis.ipynb): data,
   ATE, ITT and CACE, four models, Qini and AUUC, a paired bootstrap to check
   whether the models really differ, calibration, and the targeting payoff.
1. [Exploratory data analysis](notebooks/01_exploratory_data_analysis.ipynb):
   base rates, two-proportion significance tests, a balance check, and the four
   uplift segments.
2. [Business case](notebooks/02_business_case_profit_curves.ipynb): profit
   curves and ROI, the best targeting depth, and what uplift targeting earns
   against treating everyone or targeting at random (`src/uplift/business.py`).

## Dataset

Criteo AI Lab Uplift v2.1: about 13.9M users, 12 anonymized features
(`f0` to `f11`), randomized `treatment` (about 85% treated), an `exposure`
mediator, and `visit` and `conversion` outcomes. See
[data/README.md](data/README.md) for the schema and download details.

## What I'd do next

- **Doubly robust estimation (DR-learner).** Combine the outcome and propensity
  models so the estimate stays consistent if either one is right.
- **Observational data.** Criteo is randomized, so confounding is handled by
  design. Backdoor adjustment, sensitivity to unobserved confounding and overlap
  checks are where causal inference gets hard, and that would be the most useful
  extension.
- **Model selection.** Nested cross-validation and tuning scored by Qini instead
  of library defaults.

## References

- Diemert, Betlei, Renaudin, Amini. *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018.
- Künzel, Sekhon, Bickel, Yu. *Metalearners for estimating heterogeneous treatment effects*, PNAS 2019.
- Jaśkowski & Jaroszewicz. *Uplift modeling for clinical trial data*, ICML 2012.
- Gutierrez & Gérardy. *Causal Inference and Uplift Modelling: A Review*, 2017.

## License

MIT. See [LICENSE](LICENSE).
