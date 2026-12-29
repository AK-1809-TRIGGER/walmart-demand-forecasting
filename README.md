# Walmart Demand Forecasting

[**Open the live Streamlit dashboard**](https://abhi-walmart-forecast.streamlit.app/) · [Benchmark evidence](BACKTEST.md) · [CI checks](https://github.com/AK-1809-TRIGGER/walmart-demand-forecasting/actions)

A reproducible retail analytics portfolio project that compares five forecasting approaches on historical Walmart store sales. The central question: **when does a statistical forecast actually outperform a simple seasonal rule?**

Python · Pandas · NumPy · ARIMA · Prophet · Streamlit · GitHub Actions

| Historical sales records | Stores | Department IDs | Observed Fridays |
|---:|---:|---:|---:|
| **421,570** | **45** | **81** | **143** |

> Dataset: 2010-02-05 to 2012-10-26, from the historical [Kaggle Walmart competition](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data). This is an analytical portfolio demo, not an official Walmart system or client engagement.

## Real-world problem and solution

**Business problem:** Weekly retail sales fluctuate with seasonal and holiday patterns. Planners need a reliable way to compare forecasts before choosing an approach, rather than assuming the most complex model is always best. Sales data alone cannot reveal stock levels or estimate lost demand.

**What this project solves:**

| Issue | Implemented solution | Practical application |
|---|---|---|
| Backtest leakage can make forecasts look artificially strong | Replaced retrospectively informed baselines with training-only rules; each forecast uses a strictly earlier data window | Compare methods fairly before using a forecast for planning |
| Different stores and departments may need different models | Compared five methods across aggregate and store/department scopes, over three chronological holdouts | Check whether a simple seasonal rule outperforms complex models for a given series |
| Fragmented results make it difficult to investigate errors or variable sales | Built a read-only Streamlit evidence explorer with model selection, holiday/weekly history, department volatility thresholds and downloadable reports | A planning analyst could review volatile departments and decide where further inventory investigation is warranted |

**Verified project outcome:** Across 36 held-out weeks per scope, Prophet reduced mean fold RMSE by **9.54%** and mean fold MAE by **18.18%** versus seasonal naive on aggregate historical sales. Seasonal naive instead won the final Store 1 / Dept 1 fold. This supports scope-specific model selection rather than a universal winner; no future-sales accuracy, stockout rate, or realised savings are claimed.

**Project files:** [Analysis notebook](notebooks/walmart.ipynb) · [Forecast pipeline](src/forecasting.py) · [Backtest](src/backtest.py) · [Forecast metrics CSV](reports/rolling_fold_metrics.csv) · [Department review CSV](reports/department_volatility.csv) · [Streamlit dashboard source](streamlit_demo/app.py)

## Performance benchmarks

### Rolling-origin reliability test

**9.54% lower mean fold RMSE** and **18.18% lower mean fold MAE** for Prophet against the seasonal-naive baseline in the aggregate series, over three chronological test windows.

| Aggregate model | Mean fold RMSE (USD) ↓ | Mean fold MAE (USD) ↓ |
|---|---:|---:|
| Training mean | 1,990,367.58 | 1,453,298.71 |
| Last observation | 2,678,943.12 | 2,309,636.84 |
| 52-week seasonal naive | 1,925,737.93 | 1,510,077.65 |
| ARIMA(1,1,1) | 2,020,824.73 | 1,492,551.75 |
| **Prophet** | **1,742,031.38** | **1,235,472.32** |

- **Three** expanding training windows (107, 119, 131 Fridays), each followed by a distinct 12-week holdout: **36** held-out weeks per scope.
- Five models × three folds × two scopes = **30** model-fold evaluations. No forecast uses future sales to fit its own fold.
- The percentages compare arithmetic means of the three fold errors, not pooled RMSE or future accuracy. The training mean wins the first aggregate fold; Prophet wins the next two. At the store/department scope, Prophet has the lowest mean fold RMSE, while the seasonal baseline wins the final fold.
- One measured local evaluation of all 30 model-fold fits took approximately **18.5 seconds** (Python 3.12, historical data, local host). Not a throughput guarantee or production SLA. The Streamlit app reads cached precomputed reports rather than fitting models for each visitor.

[Full backtest methodology](BACKTEST.md) · [Fold metrics CSV](reports/rolling_fold_metrics.csv) · [Mean fold metrics CSV](reports/rolling_mean_fold_metrics.csv) · [Aligned predictions CSV](reports/rolling_fold_predictions.csv)

### Original 12-week holdout: model choice depends on scope

Train 131 weeks (through 2012-08-03), forecast all 12 Fridays from 2012-08-10 to 2012-10-26 at a fixed origin. The final window is also the last rolling-origin fold above; it is not an independent fourth test.

| Model | Aggregate RMSE (USD) ↓ | Aggregate MAE (USD) ↓ | Store 1 / Dept 1 RMSE (USD) ↓ | Store 1 / Dept 1 MAE (USD) ↓ |
|---|---:|---:|---:|---:|
| Training mean | 1,794,183.45 | 1,352,197.39 | 4,402.32 | 3,866.40 |
| Last training week | 1,969,608.58 | 1,442,375.23 | 4,684.67 | 3,413.38 |
| 52-week seasonal naive | 1,160,987.12 | 974,641.62 | **1,776.66** | **1,456.28** |
| ARIMA(1,1,1) | 1,799,569.53 | 1,342,710.17 | 3,584.57 | 3,198.07 |
| Prophet | **1,079,794.30** | **833,875.45** | 2,275.52 | 1,808.57 |

RMSE emphasises larger errors; MAE is average absolute error. Both are in USD and lower is better. A complex model is not always the best choice. See the [aggregate metrics](reports/all_stores_metrics.csv), [aggregate predictions](reports/all_stores_predictions.csv), [store/department metrics](reports/store_1_dept_1_metrics.csv), [store/department predictions](reports/store_1_dept_1_predictions.csv), and [split metadata](reports/all_stores_split.json).

## Interactive dashboard

- **Forecast benchmark:** switch between aggregate and store/department scopes, toggle forecast series alongside actuals, rank models by RMSE or MAE, inspect each rolling fold, download CSV evidence.
- **Historical sales:** explore weekly holiday/non-holiday patterns and compare total sales by store.
- **Department review:** adjust coverage and coefficient-of-variation thresholds to identify historically volatile sales patterns; download the versioned report.
- Read-only, report-driven interface. No API key, private data, external inference service or live model training is required. Free Streamlit hosting may suspend an inactive app; use the wake control if shown.

Run the dashboard locally from the repository root:

```bash
python -m pip install -r streamlit_demo/requirements.txt
streamlit run streamlit_demo/app.py
python -m unittest streamlit_demo.smoke_test -v
```

For Streamlit Community Cloud, select this repository, branch `main`, and `streamlit_demo/app.py` with Python 3.12. The adjacent dependency file is lightweight and independent of the offline model-training dependencies.

## Architecture and engineering workflow

```text
Historical target CSV + store/week metadata
   ├─ Validated join + EDA ──> weekly/store/holiday evidence
   ├─ Target-only chronological evaluation
   │    ├─ Fixed 131/12 split
   │    └─ Three expanding-origin folds
   │         └─ date-aligned predictions + RMSE/MAE tables
   └─ Department volatility + coverage review
                ↓
       versioned CSV / JSON reports
                ↓
       cached Streamlit evidence explorer
```

| Component | Implementation |
|---|---|
| Data and join validation | [`merge.py`](merge.py), [`src/data.py`](src/data.py) |
| Forecasts and scoring | [`src/forecasting.py`](src/forecasting.py), [`src/backtest.py`](src/backtest.py) |
| Descriptive analytics | [`src/EDA.py`](src/EDA.py), [`src/stockout_risk.py`](src/stockout_risk.py) |
| Chart and batch reports | [`src/reporting.py`](src/reporting.py), [`src/batch.py`](src/batch.py) |
| UI and regression checks | [`streamlit_demo/app.py`](streamlit_demo/app.py), [`streamlit_demo/smoke_test.py`](streamlit_demo/smoke_test.py), [`tests/`](tests/) |
| CI workflow | [GitHub Actions](.github/workflows/tests.yml) |

**Validation:** 33 core regression tests and one interactive Streamlit smoke-test method cover data integrity, strict chronological splitting, leakage checks, date alignment, scoring, rolling folds, report output and the app controls. CI additionally runs historical-data baseline and batch smoke checks. See current [CI history](https://github.com/AK-1809-TRIGGER/walmart-demand-forecasting/actions) for results rather than treating a static badge as proof.

## Reproduce the analysis

Python 3.12, from the repository root:

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python merge.py
python -m src.EDA
python -m src.forecasting
python -m src.forecasting --all-stores
python -m src.backtest
python -m src.stockout_risk
python -m src.reporting
python -m unittest discover -s tests -v
```

Outputs default to ignored `reports/generated/`; versioned evidence is in `reports/`. Generated joins do not replace the committed original. The rolling backtest writes a new hash-manifest directory per run. For fast evaluation, run `python -m src.forecasting --models mean_train naive_last seasonal_naive_52`. The original `python src/arima_model.py` and `python src/prophet_model.py` entry points still work; the CLI accepts `--store N --dept N`, rejects missing intermediate weeks rather than silently zero-imputing, and shares the benchmark implementation. Optional [notebook walkthrough](notebooks/walmart.ipynb) requires Jupyter separately.

### Batch and cloud preparation

`python -m src.batch` writes isolated report files and input/report hashes. Optional write-once private Cloud Storage (GCP) or S3 (AWS) export uses workload identity rather than hard-coded secrets. See the [AWS Fargate and Google Cloud Run Jobs deployment runbook](docs/CLOUD_DEPLOYMENT.md), example task definition, least-privilege policy and cleanup. Local batch and offline export behavior were tested; the included non-root Docker image and AWS/GCP deployments have not been verified. The public Streamlit evidence dashboard is hosted separately.

## Data quality and assumptions

| Input | Scope |
|---|---|
| `data/train.csv` | Historical target by Store, Dept, Date, holiday flag (421,570 records) |
| `data/stores.csv` | Store type and size (45 stores) |
| `data/features.csv` | Store/week metadata (8,190 rows, extending beyond target dates) |
| `data/merged_data.csv` | Original historical join retained for reference (421,570 rows, 20 columns) |

`merge.py` checks unique target keys, many-to-one metadata joins, coverage and holiday agreement. The revised join has 19 columns (one shared holiday field). It preserves 1,285 negative net-sales observations and does not turn missing markdowns into zero. Forecasts use the original target data, not future metadata. The earlier README's 241,338-row/25-store/80-department subset could not be reproduced from the committed data; it is not used as evidence here. Earlier `charts/` and `Output/stockout_risk_departments.csv` are retained only as historical artifacts, not current evaluation evidence.

The 10 holiday weeks averaged approximately $50.53m, and 133 non-holiday weeks averaged $46.86m. This is an association, not a causal claim. Department review uses standard deviation divided by positive mean weekly sales, flags above the arbitrary 0.50 threshold, and distinguishes incomplete coverage or missing estimates. Observed net sales are not necessarily latent demand; the dataset has no stock levels, availability or lost-sale labels, so the review cannot detect actual stockouts.

## Limitations and interview focus

- Historical experiments cover two scope choices and three chronological test windows; a different series or window may reverse model rankings.
- Baselines use training data only; ARIMA(1,1,1) and Prophet's yearly seasonality are frozen for comparison, with aligned Friday timestamps. Earlier retrospectively informed baselines are replaced, not validated as historical claims.
- Missing observations are not assumed zero. Add only features known at the forecast origin; future realised covariates may leak information.
- Actual production requires forecasting intervals, serving/data governance, scheduling, monitoring, drift and cost-aware evaluation with inventory data. The current app is a read-only historical evidence explorer, not a future forecasting service or stockout classifier.
- For an interview, explain join cardinality, chronological validation, RMSE vs MAE, why the seasonal baseline wins the final Store 1/Dept 1 test, and why sales volatility alone is insufficient for inventory decisions.

**Provenance:** The original portfolio and data artifacts are retained with linked dataset attribution. Reproducibility, validation, benchmark corrections, tests, presentation and documentation were prepared with AI assistance; the implementation and results should be reviewed before claiming independent authorship.
