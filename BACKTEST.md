# Expanding-origin benchmark

The original last 12-week holdout is retained unchanged. To test whether the forecast rankings generalize across more historical periods, the separate expanding-origin module evaluates 5 models at 3 chronological cutoffs in 2 scopes (30 model-fold evaluations, with 36 distinct held-out Fridays per scope).

```bash
python -m pip install -r requirements.txt
python -m src.backtest
python -m unittest discover -s tests -v
```

Default training windows contain 107, 119 and 131 observed Fridays. Every forecast uses its own earlier training prefix and the dates of the next 12 Fridays; the actual targets are only passed to scoring. Earlier test windows become historical data in later folds. The final original 131/12 holdout remains the same, and no model tuning uses the evaluated holdout values. Each new CLI run writes its own directory, hash manifest last, without replacing existing reports.

## Results from the committed historical data

| Aggregate scope (mean of 3 fold errors, USD) | RMSE | MAE |
|---|---:|---:|
| Training mean | 1,990,367.58 | 1,453,298.71 |
| Last observation | 2,678,943.12 | 2,309,636.84 |
| 52-week seasonal naive | 1,925,737.93 | 1,510,077.65 |
| ARIMA(1,1,1) | 2,020,824.73 | 1,492,551.75 |
| Prophet | 1,742,031.38 | 1,235,472.32 |

Prophet lowered mean fold RMSE by 9.54% and mean fold MAE by 18.18% versus seasonal naive **on these three historical aggregate folds**; mean fold RMSE is not pooled RMSE. Training mean won the first aggregate fold; Prophet won the next two. At Store 1/Dept 1 Prophet had the lowest mean fold RMSE (4,582.86 USD) while seasonal naive won the final fold (1,776.66 USD RMSE). Model selection must be based on the use case and validation, not a universal accuracy claim.

- [Per-fold metrics](reports/rolling_fold_metrics.csv)
- [Aligned out-of-sample predictions](reports/rolling_fold_predictions.csv)
- [Mean fold metrics](reports/rolling_mean_fold_metrics.csv)

The live dashboard reads small, cached precomputed outputs instead of refitting models in each visitor's session. The local 30-model-evaluation audit took approximately 18.5 seconds in one measured run (Python 3.12, local host; not a service SLA). Additional model uncertainty intervals, exogenous features known at forecast origin, data ingestion governance and scheduler/monitoring are needed for actual production. No future Walmart sales, stockout probabilities or cloud deployment are claimed.

Method reference: [Prophet diagnostics](https://facebook.github.io/prophet/docs/diagnostics.html) and [scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
