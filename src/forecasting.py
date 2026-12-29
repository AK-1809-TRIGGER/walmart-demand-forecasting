"""Compare fixed-origin forecasts on a strictly chronological weekly holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .data import DATA_DIR, ROOT, load_sales
else:  # Support the original 'python src/<script>.py' invocation.
    from data import DATA_DIR, ROOT, load_sales

MODELS = ("mean_train", "naive_last", "seasonal_naive_52", "arima", "prophet")


def weekly_series(sales: pd.DataFrame, store: int | None = None,
                  dept: int | None = None) -> pd.Series:
    """Sum observed net sales on each Friday, optionally filter to a store/department."""
    if store is not None:
        sales = sales[sales["Store"] == store]
    if dept is not None:
        sales = sales[sales["Dept"] == dept]
    if sales.empty:
        raise ValueError("No observations for requested scope.")
    series = sales.groupby("Date")["Weekly_Sales"].sum().sort_index().astype(float)
    expected = pd.date_range(series.index[0], series.index[-1], freq="W-FRI")
    if not series.index.equals(expected):
        raise ValueError("Selected series has missing/non-Friday weeks; do not zero-fill unseen sales.")
    return series.asfreq("W-FRI")


def _validate_weekly_index(index: pd.DatetimeIndex, name: str) -> None:
    if (not isinstance(index, pd.DatetimeIndex) or not len(index)
            or index.hasnans or not index.is_unique
            or not index.is_monotonic_increasing
            or not index.equals(pd.date_range(index[0], index[-1], freq="W-FRI"))):
        raise ValueError(f"{name} must be nonempty, unique, sorted contiguous Fridays.")


def chronological_split(series: pd.Series, horizon: int = 12) -> tuple[pd.Series, pd.Series]:
    _validate_weekly_index(series.index, "Series")
    if horizon < 1 or len(series) <= horizon:
        raise ValueError("Forecast horizon must leave at least one training observation.")
    return series.iloc[:-horizon].copy(), series.iloc[-horizon:].copy()


def forecast_model(model: str, train: pd.Series, future_dates: pd.DatetimeIndex) -> pd.Series:
    """Only training values and future *dates* enter the model, never holdout targets."""
    horizon = len(future_dates)
    _validate_weekly_index(train.index, "Training dates")
    _validate_weekly_index(future_dates, "Future dates")
    if future_dates[0] != train.index[-1] + pd.Timedelta(weeks=1):
        raise ValueError("First forecast date must be the next Friday after training.")
    if not np.isfinite(train.to_numpy(dtype=float)).all():
        raise ValueError("Training values must be finite.")
    if model == "mean_train":
        values = np.repeat(train.mean(), horizon)
    elif model == "naive_last":
        values = np.repeat(train.iloc[-1], horizon)
    elif model == "seasonal_naive_52":
        if len(train) < 52:
            raise ValueError("Seasonal naive requires at least 52 training weeks.")
        values = np.resize(train.iloc[-52:].to_numpy(), horizon)
    elif model == "arima":
        from statsmodels.tsa.arima.model import ARIMA
        # Fixed, lightweight ARIMA specification. Seasonal naive separately captures
        # 52-week repeat behavior; no tuning on the test set.
        scale = max(float(train.abs().median()), 1.0)
        fitted = ARIMA(train / scale, order=(1, 1, 1)).fit()
        if not fitted.mle_retvals.get("converged", False):
            raise RuntimeError("ARIMA failed to converge; no benchmark score reported.")
        values = fitted.forecast(steps=horizon).to_numpy() * scale
    elif model == "prophet":
        from prophet import Prophet
        # Weekly and daily cycles cannot be identified from one observation/week.
        fitted = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                         daily_seasonality=False, uncertainty_samples=0)
        fitted.fit(pd.DataFrame({"ds": train.index, "y": train.values}))
        forecast = fitted.predict(pd.DataFrame({"ds": future_dates}))
        values = forecast["yhat"].to_numpy()
    else:
        raise ValueError(f"Unknown model: {model}")
    if not np.isfinite(values).all():
        raise ValueError(f"{model} produced a non-finite prediction.")
    return pd.Series(values, index=future_dates, name=model, dtype=float)


def score(actual: pd.Series, prediction: pd.Series) -> dict:
    if not actual.index.equals(prediction.index):
        raise ValueError("Actuals and predictions must cover exactly the same dates.")
    if not len(actual) or not actual.index.is_unique or not actual.index.is_monotonic_increasing:
        raise ValueError("Score inputs require nonempty, unique, sorted dates.")
    values = actual.to_numpy(dtype=float)
    predicted = prediction.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(predicted).all():
        raise ValueError("Actuals and predictions must be finite.")
    with np.errstate(over="ignore", invalid="ignore"):
        error = values - predicted
        squared = error ** 2
        rmse = np.sqrt(np.mean(squared))
        mae = np.mean(np.abs(error))
    if not np.isfinite(error).all() or not np.isfinite(squared).all() or not np.isfinite(rmse) or not np.isfinite(mae):
        raise ValueError("Prediction residuals exceed finite numeric limits.")
    # Sales are in dollars; MAPE is omitted since zero/negative net sales can occur.
    return {"rmse_usd": float(rmse),
            "mae_usd": float(mae)}


def benchmark(series: pd.Series, horizon: int = 12,
              models: tuple[str, ...] = MODELS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train, test = chronological_split(series, horizon)
    predictions = pd.DataFrame({"actual": test})
    results = []
    for name in models:
        pred = forecast_model(name, train, test.index)
        predictions[name] = pred
        results.append({"model": name, **score(test, pred)})
    info = {"train_weeks": len(train), "holdout_weeks": len(test),
            "train_first": train.index[0].date().isoformat(),
            "train_last": train.index[-1].date().isoformat(),
            "holdout_first": test.index[0].date().isoformat(),
            "holdout_last": test.index[-1].date().isoformat()}
    return pd.DataFrame(results), predictions.rename_axis("Date"), info


def main(argv=None, default_models=MODELS) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--all-stores", action="store_true", help="Forecast all observed store/dept sales.")
    scope.add_argument("--store", type=int, default=1)
    parser.add_argument("--dept", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=default_models)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/generated")
    args = parser.parse_args(argv)
    if args.all_stores:
        store = dept = None
        tag = "all_stores"
    else:
        store, dept = args.store, args.dept
        tag = f"store_{store}_dept_{dept}"
    series = weekly_series(load_sales(args.data_dir), store, dept)
    metrics, predictions, info = benchmark(series, args.horizon, tuple(args.models))
    info.update({"scope": tag})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / f"{tag}_metrics.csv", index=False, float_format="%.4f")
    predictions.to_csv(args.output_dir / f"{tag}_predictions.csv", float_format="%.4f")
    (args.output_dir / f"{tag}_split.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
