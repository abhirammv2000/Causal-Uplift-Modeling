# Data

This project uses the **Criteo AI Lab Uplift Prediction** dataset (v2.1), a
large randomized controlled trial released for incrementality and uplift
research.

| | |
|---|---|
| Rows | ~13.9 million users |
| Features | `f0`-`f11`, dense anonymized floats |
| Treatment | `treatment` (1 = targeted, 0 = control); ~85% treated |
| Mediator | `exposure` (actually saw the ad) |
| Outcomes | `visit` (denser), `conversion` (rare) |
| Design | Randomized, so uplift evaluation is unbiased |

## Layout

```
data/
├── raw/        # full Criteo file (gitignored, ~290 MB compressed)
└── sample/     # small committed parquet sample so the repo runs out-of-the-box
```

## Getting the data

```bash
# 1. Full dataset (optional, large)
python scripts/download_data.py

# 2. (Re)build the committed synthetic sample
python scripts/make_sample.py
```

The committed `sample/criteo_sample.parquet` lets the notebooks, tests and the
experiment runner work right away. **It is synthetic.** `scripts/make_sample.py`
generates a Criteo-like dataset with the real schema, the same 85/15 treatment
split and low base rates. It has a stronger uplift effect and a much higher
exposure rate (0.35 against 0.036) than the real data, so the offline demo is
easy to read. Numbers computed on it are not results.

Why not a real subsample? Criteo releases the data for research but does not
grant redistribution rights, so no slice of it is committed. The results in the
top-level README come from the full 13.9M-row file. Download it, then run
`python scripts/run_experiment.py --use-raw --n-rows 2000000`. Only the figures
made from it (Qini, uplift and calibration curves) are committed.

Source: <http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz>
Citation: Diemert et al., *A Large Scale Benchmark for Uplift Modeling* (AdKDD 2018).
