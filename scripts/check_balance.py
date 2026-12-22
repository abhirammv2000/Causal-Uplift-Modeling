"""Check that randomization balanced the features, and that non-compliance is one-sided.

Usage:
    python scripts/check_balance.py              # committed synthetic sample
    python scripts/check_balance.py --use-raw    # full real Criteo data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uplift import balance, config, data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-raw", action="store_true",
                        help="use the full downloaded dataset instead of the sample")
    args = parser.parse_args()

    if args.use_raw:
        cols = config.FEATURES + [config.TREATMENT_COL, config.EXPOSURE_COL, config.VISIT_COL]
        df = data.load_raw(columns=cols)
    else:
        df = data.load_sample()

    treated = df[config.TREATMENT_COL] == 1
    table = balance.standardized_mean_differences(df)

    print(f"Rows: {len(df):,}   treated share: {treated.mean():.3f}\n")
    print(table.round(4).to_string(index=False))
    worst = table["smd"].abs().max()
    verdict = "balanced" if balance.is_balanced(table) else "NOT balanced"
    print(f"\nLargest |SMD|: {worst:.4f} -> {verdict} (threshold {balance.SMD_THRESHOLD})")

    exp_t = df.loc[treated, config.EXPOSURE_COL].mean()
    exp_c = df.loc[~treated, config.EXPOSURE_COL].mean()
    print(f"Exposure rate: treated {exp_t:.4f}, control {exp_c:.4f}")
    if exp_c == 0:
        print("No control user was exposed, so non-compliance is one-sided.")


if __name__ == "__main__":
    main()
