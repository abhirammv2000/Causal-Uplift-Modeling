"""Tests for the randomization balance check."""

import numpy as np
import pandas as pd
import pytest

from uplift import balance, config


def test_randomized_assignment_is_balanced(synthetic_df):
    table = balance.standardized_mean_differences(synthetic_df)
    assert list(table["feature"]) == config.FEATURES
    assert balance.is_balanced(table)


def test_shifted_feature_is_flagged(synthetic_df):
    df = synthetic_df.copy()
    treated = df[config.TREATMENT_COL] == 1
    df.loc[treated, "f0"] += 1.0  # one standard deviation, far past 0.1
    table = balance.standardized_mean_differences(df)
    assert table.set_index("feature").loc["f0", "smd"] > 0.9
    assert not balance.is_balanced(table)


def test_smd_matches_hand_calculation():
    df = pd.DataFrame({"f0": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0],
                       config.TREATMENT_COL: [1, 1, 1, 0, 0, 0]})
    table = balance.standardized_mean_differences(df, features=["f0"])
    # means 2 and 3, both variances 1, pooled sd 1
    assert table.loc[0, "smd"] == pytest.approx(-1.0)


def test_one_arm_only_raises():
    df = pd.DataFrame({"f0": np.arange(4.0), config.TREATMENT_COL: [1, 1, 1, 1]})
    with pytest.raises(ValueError):
        balance.standardized_mean_differences(df, features=["f0"])
