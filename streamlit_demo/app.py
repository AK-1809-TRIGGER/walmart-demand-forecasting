"""Read-only Streamlit dashboard for the versioned Walmart retrospective benchmark."""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODEL_LABELS = {
    "mean_train": "Training mean",
    "naive_last": "Last training week",
    "seasonal_naive_52": "52-week seasonal naive",
    "arima": "ARIMA(1,1,1)",
    "prophet": "Prophet",
}
SCOPES = {
    "All stores — aggregate": "all_stores",
    "Store 1 / Dept 1": "store_1_dept_1",
}
MONEY = "$%,.2f"

# Static, scoped presentation only: no custom JavaScript or third-party assets.
APP_STYLE = """
<style>
.forecast-hero {
    background: linear-gradient(115deg, #10233f 0%, #173959 68%, #12545a 100%);
    border: 1px solid #31566e;
    border-radius: 16px;
    padding: clamp(20px, 4vw, 40px);
    margin: 0 0 1.25rem;
    color: #f8fafc;
}
.forecast-hero .kicker {
    color: #a5f3d4;
    font-weight: 700;
    font-size: .77rem;
    letter-spacing: .11em;
    text-transform: uppercase;
    margin: 0 0 .55rem;
}
.forecast-hero h1 {
    color: #ffffff;
    font-size: clamp(1.75rem, 3.5vw, 2.8rem);
    line-height: 1.15;
    letter-spacing: -.035em;
    padding: 0;
    margin: 0 0 .7rem;
}
.forecast-hero p {
    color: #e0edf5;
    font-size: 1rem;
    line-height: 1.6;
    margin: 0;
    max-width: 850px;
}
[data-testid="stMainBlockContainer"] {padding-top: 3.2rem;}
[data-testid="stMetric"] {border-radius: 12px;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
@media (max-width: 640px) {
    .forecast-hero {padding: 20px 16px; border-radius: 12px;}
    [data-testid="stMainBlockContainer"] {padding-top: 2.5rem;}
}
</style>
<section class="forecast-hero" aria-label="Portfolio introduction">
    <p class="kicker">Retail analytics / Time-series evaluation</p>
    <h1>Walmart demand forecasting</h1>
    <p>Can a statistical forecast improve on a simple seasonal rule? Compare five
    approaches on chronological holdouts, explore historical sales patterns, and
    prioritise departments for further review.</p>
</section>
"""

SERIES_COLORS = {"Actual sales": "#2563eb", "Training mean": "#94a3b8",
                 "Last training week": "#a855f7", "52-week seasonal naive": "#d97706",
                 "ARIMA(1,1,1)": "#0ea5e9", "Prophet": "#0f9f83"}


def money(value):
    return f"${value:,.2f}"


@st.cache_data(show_spinner=False)
def load_csv(name):
    return pd.read_csv(REPORTS / name)


@st.cache_data(show_spinner=False)
def load_json(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


st.set_page_config(page_title="Walmart demand forecasting", page_icon="📈", layout="wide")
st.markdown(APP_STYLE, unsafe_allow_html=True)
st.caption(
    "Portfolio demonstration using committed historical data from the Kaggle Walmart "
    "forecasting competition. This is not a live Walmart system or a claim of financial "
    "impact. Forecasts are precomputed retrospective holdout predictions, not future sales."
)

try:
    audit = load_json("data_audit.json")["raw_sales"]
    weekly = load_csv("weekly_sales.csv")
    stores = load_csv("store_sales.csv")
    holiday = load_csv("holiday_week_summary.csv")
    volatility = load_csv("department_volatility.csv")
    weekly["Date"] = pd.to_datetime(weekly["Date"])
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Committed evidence could not be loaded ({type(exc).__name__}).")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sales records", f"{audit['rows']:,}", border=True)
c2.metric("Stores", f"{audit['stores']:,}", border=True)
c3.metric("Departments", f"{audit['departments']:,}", border=True)
c4.metric("Observed weeks", f"{audit['weeks']:,}", border=True)
st.caption(f"Coverage: {audit['first_week']} to {audit['last_week']} · Historical net sales, USD")

st.subheader("Real-world problem → solution → decision support")
problem, solution, use = st.columns(3, gap="medium")
with problem.container(border=True):
    st.markdown("**01 / The problem**")
    st.markdown(
        "Holiday demand and seasonal swings make retail sales hard to plan. "
        "A forecast that uses information from its own test period can appear better than it really is."
    )
with solution.container(border=True):
    st.markdown("**02 / What the project solves**")
    st.markdown(
        "Replaced retrospectively informed baselines with training-only baselines. "
        "Validated sales joins, compared five methods in chronological holdouts, "
        "and built an interactive dashboard to inspect forecast errors and sales volatility."
    )
with use.container(border=True):
    st.markdown("**03 / How a retailer could use it**")
    st.markdown(
        "A planning analyst could compare the seasonal baseline with Prophet or ARIMA, "
        "test whether the winner changes by scope, and nominate volatile departments for further review."
    )
st.caption("Decision-support illustration only: historical sales are not future orders, inventory levels, "
           "stockout labels, or proof of realised business savings. Actual stock data is needed before "
           "making replenishment decisions.")
st.markdown(
    "**Explore the project files:** "
    "[Analysis notebook](https://github.com/AK-1809-TRIGGER/walmart-demand-forecasting/blob/main/notebooks/walmart.ipynb) · "
    "[Forecast pipeline](https://github.com/AK-1809-TRIGGER/walmart-demand-forecasting/blob/main/src/forecasting.py) · "
    "[Rolling benchmark metrics](https://github.com/AK-1809-TRIGGER/walmart-demand-forecasting/blob/main/reports/rolling_fold_metrics.csv) · "
    "[Department review CSV](https://github.com/AK-1809-TRIGGER/walmart-demand-forecasting/blob/main/reports/department_volatility.csv)"
)

# Surface the versioned aggregate backtest before the interactive scope controls.
# Compute deltas from the actual committed evidence rather than fixed UI strings.
st.subheader("Measured performance | aggregate benchmark")
st.caption("Prophet versus 52-week seasonal naive · Mean errors across three chronological holdouts")
try:
    agg = load_csv("rolling_mean_fold_metrics.csv")
    agg = agg.loc[agg["scope"] == "all_stores"].set_index("model")
    baseline = agg.loc["seasonal_naive_52"]
    prophet = agg.loc["prophet"]
    rmse_gain = 100 * (1 - prophet["mean_fold_rmse_usd"] / baseline["mean_fold_rmse_usd"])
    mae_gain = 100 * (1 - prophet["mean_fold_mae_usd"] / baseline["mean_fold_mae_usd"])
    p1, p2, p3 = st.columns(3)
    p1.metric("Mean fold RMSE reduction", f"{rmse_gain:.2f}%", border=True,
              help="Relative to seasonal naive. Mean of per-fold RMSEs, not pooled RMSE.")
    p2.metric("Mean fold MAE reduction", f"{mae_gain:.2f}%", border=True,
              help="Relative to seasonal naive. Mean of per-fold MAEs.")
    p3.metric("Held-out Fridays per scope", f"{int(prophet['holdout_points'])}", border=True,
              help="Three nonoverlapping 12-week test windows.")
    st.caption(
        f"Mean fold RMSE: {money(baseline['mean_fold_rmse_usd'])} → "
        f"{money(prophet['mean_fold_rmse_usd'])}; mean fold MAE: "
        f"{money(baseline['mean_fold_mae_usd'])} → {money(prophet['mean_fold_mae_usd'])}. "
        "Lower error is better. Results are historical, not future accuracy."
    )
    st.markdown("**Runtime design:** cached report tables; no model training per visitor. "
                "[Backtest methodology and local performance evidence]"
                "(https://github.com/AK-1809-TRIGGER/walmart-demand-forecasting/blob/main/BACKTEST.md).")
except (OSError, ValueError, KeyError, ZeroDivisionError) as exc:
    st.warning(f"Aggregate summary unavailable ({type(exc).__name__}); use the original holdout below.")

st.divider()
forecast_tab, history_tab, review_tab = st.tabs(
    ["Forecast benchmark", "Historical sales", "Department review"]
)

with forecast_tab:
    st.subheader("Compare models on the same 12-week holdout")
    scope = st.selectbox("Evaluation scope", options=list(SCOPES))
    stem = SCOPES[scope]
    try:
        split = load_json(f"{stem}_split.json")
        metrics = load_csv(f"{stem}_metrics.csv")
        predictions = load_csv(f"{stem}_predictions.csv")
        predictions["Date"] = pd.to_datetime(predictions["Date"])
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Benchmark evidence could not be loaded ({type(exc).__name__}).")
        st.stop()

    best_rmse = metrics.loc[metrics["rmse_usd"].idxmin()]
    best_mae = metrics.loc[metrics["mae_usd"].idxmin()]
    left, middle, right = st.columns(3)
    left.metric("Lowest RMSE (USD)", money(best_rmse["rmse_usd"]), border=True)
    middle.metric("Lowest MAE (USD)", money(best_mae["mae_usd"]), border=True)
    right.metric("Held-out Fridays", split["holdout_weeks"], border=True)
    st.success(
        f"RMSE winner: **{MODEL_LABELS[best_rmse['model']]}** · "
        f"MAE winner: **{MODEL_LABELS[best_mae['model']]}**. "
        "The winner changes by scope; no universal winner is claimed."
    )
    st.caption(
        f"Training: {split['train_first']} to {split['train_last']} "
        f"({split['train_weeks']} weeks). Held out: {split['holdout_first']} "
        f"to {split['holdout_last']} ({split['holdout_weeks']} weeks)."
    )
    labels = st.multiselect(
        "Forecast series to compare",
        options=list(MODEL_LABELS.values()),
        default=[MODEL_LABELS[k] for k in ("seasonal_naive_52", "arima", "prophet")],
        key="series",
    )
    selected = [key for key, label in MODEL_LABELS.items() if label in labels]
    chart = predictions[["Date", "actual", *selected]].set_index("Date")
    chart = chart.rename(columns={"actual": "Actual sales", **MODEL_LABELS})
    st.line_chart(chart, y_label="Weekly net sales (USD)", x_label="Holdout Friday",
                  color=[SERIES_COLORS[col] for col in chart.columns],
                  alt="Actual historical weekly net sales versus selected forecast models.")
    if not selected:
        st.caption("Choose a forecast series to compare it with actual sales.")

    metric = st.radio(
        "Rank models by", ["RMSE", "MAE"], horizontal=True, key="rank_metric"
    )
    column = {"RMSE": "rmse_usd", "MAE": "mae_usd"}[metric]
    ranked = metrics.sort_values(column).copy()
    ranked["model"] = ranked["model"].map(MODEL_LABELS)
    st.bar_chart(ranked.set_index("model")[column], horizontal=True, color="#168875",
                 x_label=f"{metric} (USD)", y_label="Forecast model")
    st.dataframe(
        ranked.rename(columns={"model": "Model", "rmse_usd": "RMSE (USD)",
                               "mae_usd": "MAE (USD)"}),
        hide_index=True,
        column_config={
            "RMSE (USD)": st.column_config.NumberColumn(format="dollar"),
            "MAE (USD)": st.column_config.NumberColumn(format="dollar"),
        },
    )
    st.download_button(
        "Download original holdout predictions (CSV)",
        (REPORTS / f"{stem}_predictions.csv").read_bytes(),
        file_name=f"{stem}_predictions.csv",
        mime="text/csv",
    )
    with st.expander("How this benchmark works"):
        st.markdown(
            "All models use **one fixed training cutoff**; no holdout sales are used "
            "for fitting or feature generation. Compare ARIMA(1,1,1), Prophet with annual "
            "seasonality, and three transparent baselines. RMSE weights large errors more; "
            "MAE is average absolute error. Both are in USD; lower is better. This is one "
            "holdout window; see the rolling-origin reliability check below for additional evidence."
        )

    st.subheader("Rolling-origin reliability check")
    st.caption("Three expanding training windows (107, 119, 131 Fridays), each followed by a distinct 12-week holdout. Means weight the three folds equally, not pooled RMSE.")
    try:
        rolling_summary = load_csv("rolling_mean_fold_metrics.csv")
        rolling_folds = load_csv("rolling_fold_metrics.csv")
        scoped_rolling = rolling_summary.loc[rolling_summary["scope"] == stem].copy()
        scoped_folds = rolling_folds.loc[rolling_folds["scope"] == stem].copy()
        if scoped_rolling.empty or scoped_folds.empty:
            raise ValueError("Selected scope has no rolling-origin evidence.")
        scoped_rolling["model"] = scoped_rolling["model"].map(MODEL_LABELS)
        scoped_folds["model"] = scoped_folds["model"].map(MODEL_LABELS)
        st.dataframe(scoped_rolling[["model","folds","holdout_points","mean_fold_rmse_usd","mean_fold_mae_usd"]]
                     .sort_values("mean_fold_rmse_usd")
                     .rename(columns={"model":"Model","folds":"Folds","holdout_points":"Held-out weeks",
                         "mean_fold_rmse_usd":"Mean fold RMSE (USD)","mean_fold_mae_usd":"Mean fold MAE (USD)"}),
                     hide_index=True, column_config={"Mean fold RMSE (USD)":st.column_config.NumberColumn(format="dollar"),
                         "Mean fold MAE (USD)":st.column_config.NumberColumn(format="dollar")})
        with st.expander("View individual historical folds"):
            st.dataframe(scoped_folds[["fold","model","train_last","holdout_first","holdout_last","rmse_usd","mae_usd"]]
                         .rename(columns={"fold":"Fold","model":"Model","train_last":"Training through",
                            "holdout_first":"Holdout start","holdout_last":"Holdout end","rmse_usd":"RMSE (USD)","mae_usd":"MAE (USD)"}),
                         hide_index=True)
        st.download_button("Download all rolling-origin fold metrics (CSV)",
                           (REPORTS/"rolling_fold_metrics.csv").read_bytes(),
                           file_name="rolling_fold_metrics.csv",mime="text/csv",key="rolling_folds_download")
        st.caption("Historical robustness check only. No guarantee of future sales, and not all folds/models have the same winner.")
    except (OSError,ValueError,KeyError) as exc:
        st.warning(f"Rolling-origin evidence unavailable ({type(exc).__name__}); original holdout benchmark remains available.")


with history_tab:
    st.subheader("Historical weekly net sales")
    mode = st.radio(
        "Weeks to display", ["All weeks", "Holiday weeks only", "Non-holiday weeks only"],
        horizontal=True,
    )
    selected_weeks = weekly
    if mode == "Holiday weeks only":
        selected_weeks = weekly[weekly["IsHoliday"]]
    elif mode == "Non-holiday weeks only":
        selected_weeks = weekly[~weekly["IsHoliday"]]
    st.line_chart(
        selected_weeks.set_index("Date")["Weekly_Sales"],
        y_label="Weekly net sales (USD)", x_label="Friday", color="#0f9f83",
    )
    st.caption(
        f"{len(selected_weeks)} weeks in view; the series preserves negative net-sales "
        "observations in the underlying aggregation."
    )
    st.subheader("Holiday vs non-holiday weeks")
    h = holiday.copy()
    h["Week type"] = h["IsHoliday"].map({True: "Holiday", False: "Non-holiday"})
    st.dataframe(
        h[["Week type", "mean", "count"]].rename(
            columns={"mean": "Mean weekly sales (USD)", "count": "Weeks"}
        ),
        hide_index=True,
        column_config={"Mean weekly sales (USD)": st.column_config.NumberColumn(format="dollar")},
    )
    st.caption("Descriptive association; not proof of a causal holiday effect.")
    st.subheader("Total historical net sales by store")
    top_n = st.slider("Top stores to show", min_value=5, max_value=45, value=10, step=5)
    s = stores.nlargest(top_n, "total_net_sales").copy()
    s["Store"] = s["Store"].map(lambda x: f"Store {int(x)}")
    st.bar_chart(s.set_index("Store")["total_net_sales"], horizontal=True, color="#168875",
                 x_label="Cumulative historical net sales (USD)", y_label="Store")

with review_tab:
    st.subheader("Department volatility review")
    st.warning(
        "Sales volatility is not a stockout probability or a validated inventory classifier. "
        "The dataset does not include actual stock levels or lost demand."
    )
    threshold = st.slider(
        "Coefficient of variation review threshold", 0.0, 4.0, 0.50, 0.05,
        help="Adjust the descriptive threshold; the versioned report uses 0.50.",
    )
    minimum_coverage = st.slider("Minimum observed-week coverage (%)", 0, 100, 50, 5)
    eligible = volatility.loc[
        (volatility["coverage_pct"] >= minimum_coverage)
        & volatility["coefficient_of_variation"].notna()
    ].copy()
    flagged = eligible.loc[eligible["coefficient_of_variation"] >= threshold].sort_values(
        "coefficient_of_variation", ascending=False
    )
    a, b = st.columns(2)
    a.metric("Departments eligible", len(eligible), border=True)
    b.metric("Departments above threshold", len(flagged), border=True)
    st.caption(
        "CV = standard deviation / positive mean weekly net sales. Missing estimates "
        "and departments below the minimum coverage are excluded, not treated as zero."
    )
    if flagged.empty:
        st.info("No departments match the selected threshold and coverage filters.")
    else:
        st.dataframe(
            flagged[["Dept", "observed_weeks", "coverage_pct",
                     "avg_weekly_sales", "coefficient_of_variation"]].rename(
                columns={"Dept": "Department", "observed_weeks": "Observed weeks",
                         "coverage_pct": "Coverage (%)", "avg_weekly_sales": "Mean weekly sales (USD)",
                         "coefficient_of_variation": "Coefficient of variation"}
            ),
            hide_index=True,
            column_config={"Mean weekly sales (USD)": st.column_config.NumberColumn(format="dollar")},
        )
    st.download_button(
        "Download original department report (CSV)",
        (REPORTS / "department_volatility.csv").read_bytes(),
        file_name="department_volatility.csv", mime="text/csv",
    )

st.divider()
st.caption("Data and methodology: [Kaggle competition](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data) · "
           "[GitHub repository, source code and evidence](https://github.com/AK-1809-TRIGGER/walmart-demand-forecasting)")

