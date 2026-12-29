# Walmart weekly sales forecasting

**[Open live Streamlit demo](https://abhi-walmart-forecast.streamlit.app/)** · Explore the historical holdout and compare forecasting methods.

A reproducible data-science portfolio project exploring historical retail sales and comparing simple and statistical forecasts with a chronological holdout. The project asks: **does ARIMA or Prophet actually improve on a simple seasonal rule?**

> Historical Kaggle competition data, not a live Walmart system or client engagement. Forecast scores are retrospective test errors; the department indicator is a historical sales-volatility proxy, not a validated stockout probability.

## Results at a glance

**All committed sales records:** 421,570 store/dept/week observations, 45 stores, 81 distinct department IDs, 143 Fridays (2010-02-05 to 2012-10-26). The raw CSV and previously committed merged CSV both have these counts. The earlier README listed 241,338 rows / 25 stores / 80 departments; that subset was not reproduced from the committed data, so it is not used here. The revised merge retains 421,570 rows with 19 columns (one shared holiday field rather than duplicate `IsHoliday_x` / `IsHoliday_y`).

### Leakage-free, fixed-origin holdout

- Train: **131 weeks**, 2010-02-05 to 2012-08-03.
- Holdout: **12 weeks**, 2012-08-10 to 2012-10-26 (both scopes).
- Forecast every holdout Friday from a single cutoff; no actual holdout targets are used for fit, baseline, tuning or lag features.
- Baselines: constant **training** mean, last training observation, and last year's corresponding week (52-week seasonal naive).
- Models: ARIMA(1,1,1) and Prophet (yearly seasonality; daily/weekly disabled because the observations are weekly). Neither model uses future sales or unknown covariates.

| Model | Store 1 / Dept 1 RMSE ($) | Store 1 / Dept 1 MAE ($) | Aggregate RMSE ($) | Aggregate MAE ($) |
|---|---:|---:|---:|---:|
| Training mean | 4,402.32 | 3,866.40 | 1,794,183.45 | 1,352,197.39 |
| Last training week | 4,684.67 | 3,413.38 | 1,969,608.58 | 1,442,375.23 |
| 52-week seasonal naive | **1,776.66** | **1,456.28** | 1,160,987.12 | 974,641.62 |
| ARIMA(1,1,1) | 3,584.57 | 3,198.07 | 1,799,569.53 | 1,342,710.17 |
| Prophet | 2,275.52 | 1,808.57 | **1,079,794.30** | **833,875.45** |

These numbers come from the same test dates and frozen definitions, with validated Pandas joins and Pandas/NumPy aggregation. Lower is better. Aggregate Prophet had the lowest errors **at the aggregate scope**; seasonal naive was better at Store 1 / Dept 1. The model choice is not universal; a different test period, scope or feature availability could reverse the result. No training accuracy or financial impact is claimed.

**Inspect the evidence:** [store/department metrics](reports/store_1_dept_1_metrics.csv) · [store/department predictions](reports/store_1_dept_1_predictions.csv) · [all-store metrics](reports/all_stores_metrics.csv) · [all-store predictions](reports/all_stores_predictions.csv) · [split metadata](reports/all_stores_split.json).

Compared with the earlier notebook, the holdout mean and standard deviation are no longer used to construct a retrospectively informed baseline. Forecast dates are now the actual Friday holdout timestamps (rather than default Sunday weeks). The ARIMA configuration has been standardized to a fixed nonseasonal model, with annual seasonality represented in the explicit seasonal-naive benchmark. This is a new evaluation, not confirmation of the earlier resume metrics.

## Interactive Streamlit demo

The AI-assisted dashboard explores **versioned, precomputed evidence**: switch between the two evaluation scopes, compare forecast series and rank models by RMSE/MAE, filter holiday weeks and top stores, and explore the department volatility review with coverage and threshold controls. The demo does not retrain models at runtime, access private data, or call a paid service. It is a historical portfolio demo, not a live inventory or sales forecasting system.

Run locally from the repository root (Python 3.12):

```bash
python -m pip install -r streamlit_demo/requirements.txt
streamlit run streamlit_demo/app.py
# Exercise the actual Streamlit entry point and interactive controls
python -m unittest streamlit_demo.smoke_test
```

Free Streamlit Community Cloud deployment: choose `AK-1809-TRIGGER/walmart-demand-forecasting`, branch `main`, main file `streamlit_demo/app.py`, Python 3.12. The adjacent dependency file keeps this read-only dashboard lightweight. No API key or secrets are required.

## Reproduce locally

Python 3.12; no tokens or paid cloud resources required. From the repository root:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 1. Validate raw inputs and reproduce the joined dataset.
python merge.py
# 2. Descriptive statistics and data quality.
python -m src.EDA
# 3. Comparable 12-week forecasting evaluation on both scopes.
python -m src.forecasting
python -m src.forecasting --all-stores
# 4. Department volatility (descriptive, not a stockout classifier).
python -m src.stockout_risk
# 5. Render charts from the generated prediction / metric tables.
python -m src.reporting
# 6. Run the regression tests.
python -m unittest discover -s tests -v
```

Outputs default to `reports/generated/` (ignored by Git), separate from versioned evidence in `reports/`. The generated joined CSV does not overwrite the original. Use `--output-dir reports` or `--output reports/department_volatility.csv` only when intentionally refreshing the committed result snapshots.

For faster iteration without fitting ARIMA/Prophet:

```bash
python -m src.forecasting --models mean_train naive_last seasonal_naive_52
```

The original script entry points also work: `python src/arima_model.py` or `python src/prophet_model.py`. They run the same baselines and specified model. To explore other series, use `--store N --dept N`; series with absent intermediate weeks are rejected instead of silently zero-imputing sales.

Optional notebook walkthrough: [notebooks/walmart.ipynb](notebooks/walmart.ipynb) reuses these exact functions rather than duplicating model code. Install Jupyter separately (`python -m pip install jupyter`) if needed.

## Batch packaging and cloud preparation

The versioned batch can run locally with `python -m src.batch`, or in the supplied non-root Docker image. It writes separate report files and a manifest with input/report hashes; optional write-once export to private Cloud Storage (GCP) or S3 (AWS) uses provider workload identity rather than hard-coded secrets.

See the [AWS ECS Fargate and Google Cloud Run Jobs deployment runbook](docs/CLOUD_DEPLOYMENT.md), including local image smoke-test instructions, example task definition, least-privilege setup, costs, failure checks and cleanup. The full batch and offline artifact upload behavior were tested locally. Docker and AWS/GCP deployments have **not** been verified. The public Streamlit evidence dashboard is hosted separately.

## Data and business interpretation

### Sources and validation

Dataset: [Walmart Recruiting – Store Sales Forecasting (Kaggle)](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data).

| File | Scope |
|---|---|
| `data/train.csv` | Historical target by Store, Dept, Date and holiday flag (421,570 rows) |
| `data/stores.csv` | Lookup of store type and size (45 stores) |
| `data/features.csv` | Store/week features such as CPI, temperature, fuel and markdowns (8,190 rows extending beyond observed target dates) |
| `data/merged_data.csv` | Original historical join preserved for reference (421,570 rows, 20 columns) |

`merge.py` verifies unique store/department/date target keys, many-to-one metadata matches, complete key coverage, and holiday agreement. It preserves 1,285 negative net-sales observations (returns/adjustments may contribute) and leaves missing markdown values missing rather than treating them as zero. Forecasts use the original target CSV, not future metadata.

The report compares historical weekly network sales: 10 holiday weeks averaged approximately $50.53 million, while 133 nonholiday weeks averaged $46.86 million. The difference is descriptive, not proof that holidays causally raised sales. Store coverage and department mix can vary over time.

### Volatility review signal

Compute each department's observed weekly total across stores, then calculate standard deviation divided by positive mean net sales (coefficient of variation). `high_volatility_flag` uses a transparent, arbitrary 0.50 threshold. The report includes observed-week count and coverage so sparsity is visible. Nonpositive means and single-observation groups yield a missing estimate and flag, not a falsely reassuring zero.

[Department volatility report](reports/department_volatility.csv). Departments with high volatility may merit inventory review, but *actual stockouts cannot be identified from historical sales alone*. The dataset has no stock level, on-shelf availability, lost-sale or replenishment labels; observed sales are an imperfect proxy for latent demand.

## Engineering structure

```text
merge.py                 Validated join command
src/data.py              Decoupled ingestion and metadata checks
src/forecasting.py       Shared chronological benchmark and strict date alignment
src/arima_model.py       ARIMA entry point
src/prophet_model.py     Prophet entry point
src/EDA.py               Weekly and store-level descriptive output
src/stockout_risk.py    Historical coefficient-of-variation review signal
src/reporting.py         Charts generated directly from result files
tests/test_pipeline.py   Regression tests for split, leakage, metrics, joins and volatility
reports/                 Versioned CSV / JSON evidence from the new evaluation
notebooks/               Interactive walkthrough reusing the same code
.github/workflows/       Unit-test and baseline smoke-test workflow
```

The earlier `charts/` and `Output/stockout_risk_departments.csv` are retained as historical project artifacts, **not current evaluation evidence**. Regenerate updated plots with `src.reporting`. GitHub Actions workflow is supplied; local tests and both full benchmarks were run, not a claim of a remote CI result.

## Limitations and responsible next steps

- Results cover one 12-week window and two scope choices. Use rolling-origin evaluation before claiming a robust winner.
- For individual stores and departments, compare a common date range and count missing weeks; do not infer that absent rows have zero sales.
- Add only covariates known at the forecast origin (e.g., planned promotions); realized future external features may leak information.
- Evaluate intervals, forecast bias, and cost-aware inventory policies with actual availability and stock data.
- The interactive evidence dashboard shows the versioned benchmark, not a live forecast service or an inventory-management API.

## Interview walkthrough

1. Explain the grain of the target and how many-to-one joins prevent duplicated sales.
2. Explain why chronological split and a fixed forecast origin matter more than a random train/test split for time-series data.
3. Explain RMSE (penalizes large errors more) and MAE (average absolute dollar error). Discuss why the simple seasonal benchmark beat the two complex models for Store 1 / Dept 1.
4. Show the CSV predictions and date-aligned scoring rather than just quoting a percentage.
5. Explain why demand volatility does not prove a stockout and what additional data is necessary.

Portfolio revision: reproducibility, validation, benchmark corrections, tests and documentation were prepared with AI assistance; the implemented changes and results should be reviewed and explained before claiming them as independent work.

## Rolling-origin robustness check

The original single-holdout benchmark above is preserved. The additional expanding-origin backtest evaluates three nonoverlapping 12-week holdouts for both scopes and reports mean fold RMSE/MAE, not pooled RMSE or future-sales accuracy. See [methodology, results, and reproduction commands](BACKTEST.md) and the rolling-origin section of the existing live dashboard.
