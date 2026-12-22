"""Check that randomization balanced the covariates.

In a randomized trial the treated and control groups should look the same on
every pre-treatment feature. The standardized mean difference (SMD) puts each
feature's gap on a common scale: the difference in means divided by the pooled
standard deviation. An |SMD| under 0.1 is the usual rule of thumb for balance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

SMD_THRESHOLD = 0.1


def standardized_mean_differences(
    df: pd.DataFrame,
    features: list[str] | None = None,
    treatment_col: str = config.TREATMENT_COL,
) -> pd.DataFrame:
    """One row per feature: treated mean, control mean, and SMD."""
    features = features or config.FEATURES
    treated = df[treatment_col] == 1
    if treated.all() or not treated.any():
        raise ValueError("Need both treated and control rows to check balance.")
    rows = []
    for col in features:
        a = df.loc[treated, col].astype("float64")
        b = df.loc[~treated, col].astype("float64")
        pooled_sd = np.sqrt((a.var() + b.var()) / 2)
        smd = (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else 0.0
        rows.append((col, a.mean(), b.mean(), smd))
    return pd.DataFrame(rows, columns=["feature", "mean_treated", "mean_control", "smd"])


def is_balanced(smd_table: pd.DataFrame, threshold: float = SMD_THRESHOLD) -> bool:
    """True when every feature's |SMD| is under the threshold."""
    return bool((smd_table["smd"].abs() < threshold).all())
