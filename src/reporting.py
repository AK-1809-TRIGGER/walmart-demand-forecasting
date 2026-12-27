"""Create charts from versioned benchmark CSVs, without manually entered scores."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __package__:
    from .data import ROOT
else:
    from data import ROOT


def plots(report_dir: Path) -> None:
    scope_map = {"store_1_dept_1": ("Store 1 • Department 1", 1_000, "Thousands USD"),
                 "all_stores": ("Network • observed weekly sales", 1_000_000, "Millions USD")}
    colors = {"actual": "#172554", "mean_train": "#64748b", "naive_last": "#94a3b8",
              "seasonal_naive_52": "#008D83", "arima": "#A04F00", "prophet": "#0071CE"}
    labels = {"actual": "Actual", "mean_train": "Training mean", "naive_last": "Last train week",
              "seasonal_naive_52": "52-week naive", "arima": "ARIMA", "prophet": "Prophet"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for row, (key, (name, div, units)) in enumerate(scope_map.items()):
        metrics = pd.read_csv(report_dir / f"{key}_metrics.csv").sort_values("rmse_usd", ascending=True)
        pred = pd.read_csv(report_dir / f"{key}_predictions.csv", parse_dates=["Date"])
        for column in pred.columns[1:]:
            axes[row, 0].plot(pred.Date, pred[column] / div, label=labels[column],
                              color=colors[column], linewidth=2.3 if column == "actual" else 1.6,
                              linestyle="-" if column == "actual" else "--",
                              marker="o" if column == "actual" else None)
        axes[row, 0].set_title(f"{name}: 12-week holdout", loc="left", fontweight="bold")
        axes[row, 0].set_ylabel(units)
        axes[row, 0].tick_params(axis="x", labelrotation=25)
        axes[row, 0].legend(fontsize=7, ncol=2)
        axes[row, 0].grid(axis="y", alpha=.2)
        bars = axes[row, 1].barh([labels[x] for x in metrics.model], metrics.rmse_usd / div,
                                 color=[colors[x] for x in metrics.model])
        axes[row, 1].invert_yaxis()
        axes[row, 1].set_title("RMSE • lower is better", loc="left", fontweight="bold")
        axes[row, 1].set_xlabel(units)
        axes[row, 1].bar_label(bars, fmt="%.2f", fontsize=8, padding=4)
        axes[row, 1].set_xlim(0, max(metrics.rmse_usd / div) * 1.20)
        axes[row, 1].grid(axis="x", alpha=.15)
    fig.suptitle("Walmart historical sales | fixed-origin evaluation", fontsize=15, fontweight="bold")
    fig.savefig(report_dir / "forecast_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    weekly = pd.read_csv(report_dir / "weekly_sales.csv", parse_dates=["Date"])
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    ax.plot(weekly.Date, weekly.Weekly_Sales / 1e6, color="#0071CE", linewidth=1.8,
            label="Observed weekly net sales")
    holiday = weekly[weekly.IsHoliday]
    ax.scatter(holiday.Date, holiday.Weekly_Sales / 1e6, color="#A04F00", s=25,
               marker="o", zorder=3, label="Holiday weeks")
    ax.set(title="Historical weekly sales • all observed stores", ylabel="Millions USD", xlabel="Week")
    ax.grid(axis="y", alpha=.18)
    ax.legend(loc="upper left")
    fig.savefig(report_dir / "weekly_sales.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/generated")
    plots(parser.parse_args().report_dir)
