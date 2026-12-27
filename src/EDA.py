"""Reproducible descriptive reports; no causal inference or stockout labels."""
import argparse
import json
from pathlib import Path

if __package__:
    from .data import DATA_DIR, ROOT, dataset_summary, load_sales
else:
    from data import DATA_DIR, ROOT, dataset_summary, load_sales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/generated")
    args = parser.parse_args()
    sales = load_sales(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    weekly = sales.groupby(["Date", "IsHoliday"], as_index=False)["Weekly_Sales"].sum()
    weekly.to_csv(args.output_dir / "weekly_sales.csv", index=False)
    # Compare averages of weekly network totals, not individual store/dept rows.
    holiday = weekly.groupby("IsHoliday")["Weekly_Sales"].agg(["mean", "count"]).reset_index()
    holiday.to_csv(args.output_dir / "holiday_week_summary.csv", index=False)
    stores = sales.groupby("Store")["Weekly_Sales"].sum().sort_values(ascending=False)
    stores.rename("total_net_sales").to_csv(args.output_dir / "store_sales.csv")
    print(json.dumps(dataset_summary(sales), indent=2))
    print(holiday.to_string(index=False))


if __name__ == "__main__":
    main()
