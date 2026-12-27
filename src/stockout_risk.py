"""Historical demand volatility proxy; not a stockout classifier."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .data import DATA_DIR, ROOT, load_sales
else:  # Support the original 'python src/<script>.py' invocation.
    from data import DATA_DIR, ROOT, load_sales


def department_volatility(sales: pd.DataFrame, threshold: float = 0.50) -> pd.DataFrame:
    # Aggregate per calendar week across observed stores before calculating CV.
    # Do not treat absent department-week observations as zero net sales.
    weekly = sales.groupby(["Dept", "Date"], as_index=False)["Weekly_Sales"].sum()
    result = weekly.groupby("Dept")["Weekly_Sales"].agg(
        observed_weeks="count", avg_weekly_sales="mean", peak_weekly_sales="max",
        std_weekly_sales="std").reset_index()
    result["coverage_pct"] = 100 * result["observed_weeks"] / sales["Date"].nunique()
    # CV is only interpretable for positive means and >=2 observations.
    valid = (result["avg_weekly_sales"] > 0) & (result["observed_weeks"] >= 2)
    result["coefficient_of_variation"] = np.nan
    result.loc[valid, "coefficient_of_variation"] = (
        result.loc[valid, "std_weekly_sales"] / result.loc[valid, "avg_weekly_sales"])
    # Use a nullable flag so invalid estimates are not misrepresented as low volatility.
    result["high_volatility_flag"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result.loc[valid, "high_volatility_flag"] = result.loc[valid, "coefficient_of_variation"] > threshold
    return result.sort_values("coefficient_of_variation", ascending=False, na_position="last")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/generated/department_volatility.csv")
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold < 0:
        parser.error("--threshold must be finite and nonnegative")
    result = department_volatility(load_sales(args.data_dir), args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.4f")
    print(result.head(10).to_string(index=False))
    print("Note: high historical volatility is a review signal, not evidence of stockout or inventory levels.")


if __name__ == "__main__":
    main()
