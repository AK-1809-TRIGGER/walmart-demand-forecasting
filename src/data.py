"""Read and validate the public Kaggle competition data committed to this repo."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
KEY = ["Store", "Dept", "Date"]


def load_sales(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    sales = pd.read_csv(Path(data_dir) / "train.csv", parse_dates=["Date"])
    required = {*KEY, "Weekly_Sales", "IsHoliday"}
    if not required.issubset(sales.columns):
        raise ValueError(f"Missing sales columns: {required - set(sales.columns)}")
    if sales.empty or sales[list(required)].isna().any().any():
        raise ValueError("Sales dataset must be nonempty, with no null target or keys.")
    if sales.duplicated(KEY).any():
        raise ValueError("Duplicate Store/Dept/Date keys in train.csv.")
    if not pd.api.types.is_numeric_dtype(sales["Weekly_Sales"]):
        raise ValueError("Weekly_Sales must be numeric.")
    if not np.isfinite(sales["Weekly_Sales"].to_numpy(dtype=float)).all():
        raise ValueError("Weekly_Sales must be finite.")
    if not pd.api.types.is_datetime64_any_dtype(sales["Date"]) or not sales["Date"].dt.dayofweek.eq(4).all():
        raise ValueError("Sales dates must parse as Fridays.")
    return sales.sort_values(KEY).reset_index(drop=True)


def merge_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Many-to-one joins; fail rather than silently multiplying/dropping sales rows."""
    data_dir = Path(data_dir)
    sales = load_sales(data_dir)
    stores = pd.read_csv(data_dir / "stores.csv")
    features = pd.read_csv(data_dir / "features.csv", parse_dates=["Date"])
    # The two input tables agree on IsHoliday in this committed dataset; include
    # it as a join key and validate full matches rather than leaving x/y columns.
    merged = sales.merge(stores, on="Store", how="left", validate="many_to_one",
                         indicator="_store_match")
    if not merged["_store_match"].eq("both").all():
        raise ValueError("Store metadata missing for one or more sales records.")
    merged = merged.drop(columns="_store_match").merge(
        features, on=["Store", "Date", "IsHoliday"], how="left",
        validate="many_to_one", indicator="_feature_match")
    if not merged["_feature_match"].eq("both").all():
        raise ValueError("Feature or holiday metadata missing for one or more sales records.")
    merged = merged.drop(columns="_feature_match")
    merged["Year"] = merged["Date"].dt.year
    merged["Month"] = merged["Date"].dt.month
    merged["Week"] = merged["Date"].dt.isocalendar().week.astype(int)
    # Missing markdown values and negative net sales are retained, not invented.
    return merged


def dataset_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "stores": df["Store"].nunique(),
        "departments": df["Dept"].nunique(),
        "weeks": df["Date"].nunique(),
        "first_week": df["Date"].min().date().isoformat(),
        "last_week": df["Date"].max().date().isoformat(),
        "negative_net_sales_rows": int(df["Weekly_Sales"].lt(0).sum()),
    }
