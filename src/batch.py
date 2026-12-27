"""Run and optionally publish a versioned historical forecasting batch."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

from .artifact_store import parse_destination, upload_reports
from .data import DATA_DIR, ROOT, dataset_summary, load_sales, merge_data
from .forecasting import MODELS, benchmark, weekly_series
from .stockout_risk import department_volatility


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid4().hex[:12]}"


def run_batch(data_dir: Path, output_dir: Path, *, run_id: str,
              models: tuple[str, ...] = MODELS, horizon: int = 12,
              output_uri: str | None = None) -> Path:
    """Save isolated result artifacts, then publish the manifest after all succeed."""
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id)):
        raise ValueError("Run ID must be a safe path component (letters, numbers, _, -).")
    if not models or len(set(models)) != len(models) or not set(models) <= set(MODELS):
        raise ValueError("Choose nonempty, unique supported models.")
    if output_uri:
        parse_destination(output_uri)
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    data_dir = Path(data_dir)
    sales = load_sales(data_dir)
    merged = merge_data(data_dir)
    data_summary = {"raw": dataset_summary(sales), "validated_merge": dataset_summary(merged)}
    del merged
    (run_dir / "data_summary.json").write_text(json.dumps(data_summary, indent=2) + "\n")
    print(json.dumps({"event": "data_validated", "run_id": run_id, "rows": len(sales)}))

    for name, store, dept in (("store_1_dept_1", 1, 1), ("all_stores", None, None)):
        metrics, predictions, split = benchmark(weekly_series(sales, store, dept), horizon, models)
        metrics.to_csv(run_dir / f"{name}_metrics.csv", index=False, float_format="%.4f")
        predictions.to_csv(run_dir / f"{name}_predictions.csv", float_format="%.4f")
        split["scope"] = name
        (run_dir / f"{name}_split.json").write_text(json.dumps(split, indent=2) + "\n")
        print(json.dumps({"event": "benchmark_completed", "scope": name,
                          "metrics": metrics.to_dict(orient="records")}))

    weekly = sales.groupby(["Date", "IsHoliday"], as_index=False)["Weekly_Sales"].sum()
    weekly.to_csv(run_dir / "weekly_sales.csv", index=False)
    department_volatility(sales).to_csv(run_dir / "department_volatility.csv",
                                       index=False, float_format="%.4f")
    # Manifest is an explicit success marker for local computation. When publishing,
    # upload reports first and manifest last so partial remote writes are detectable.
    manifest = {
        "run_id": run_id, "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_weeks": horizon, "models": list(models), "status": "complete",
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("numpy", "pandas", "statsmodels", "prophet")},
        "inputs": {name: digest(data_dir / name) for name in
                   ("train.csv", "stores.csv", "features.csv")},
        "reports": {path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}
                    for path in sorted(run_dir.iterdir())},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if output_uri:
        destination = upload_reports(run_dir, output_uri)
        print(json.dumps({"event": "artifact_upload_completed", "destination": destination}))
    print(json.dumps({"event": "batch_completed", "run_id": run_id, "local_output": str(run_dir)}))
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(os.getenv("BATCH_OUTPUT_DIR", ROOT / "reports/generated")))
    parser.add_argument("--output-uri", default=os.getenv("BATCH_OUTPUT_URI") or None)
    parser.add_argument("--run-id", default=None, help="Unique label; defaults to UTC + random suffix.")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--horizon", type=int, default=12)
    args = parser.parse_args()
    run_batch(args.data_dir, args.output_dir, run_id=args.run_id or new_run_id(),
              models=tuple(args.models), horizon=args.horizon, output_uri=args.output_uri)


if __name__ == "__main__":
    main()
