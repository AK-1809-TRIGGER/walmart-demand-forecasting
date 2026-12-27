"""Generate a validated merged dataset without overwriting the committed CSV."""
import argparse
import json
from pathlib import Path

from src.data import DATA_DIR, ROOT, dataset_summary, merge_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/generated/merged_data.csv")
    args = parser.parse_args()
    merged = merge_data(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)
    print(json.dumps(dataset_summary(merged), indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
