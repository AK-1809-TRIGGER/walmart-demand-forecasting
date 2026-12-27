"""Regression tests for validation, chronological evaluation and proxy flags."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import dataset_summary, load_sales, merge_data
from src.forecasting import benchmark, chronological_split, forecast_model, score, weekly_series
from src.stockout_risk import department_volatility


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.series = pd.Series(
            np.arange(70.0), index=pd.date_range("2020-01-03", periods=70, freq="W-FRI"))

    def test_split_and_fixed_origin_baselines(self):
        train, test = chronological_split(self.series, 12)
        self.assertEqual((len(train), len(test)), (58, 12))
        self.assertLess(train.index.max(), test.index.min())
        np.testing.assert_allclose(forecast_model("mean_train", train, test.index), 28.5)
        np.testing.assert_allclose(forecast_model("naive_last", train, test.index), 57.0)
        np.testing.assert_allclose(
            forecast_model("seasonal_naive_52", train, test.index), np.arange(6.0, 18.0))

    def test_heldout_values_cannot_change_predictions(self):
        models = ("mean_train", "naive_last", "seasonal_naive_52")
        _, predictions, _ = benchmark(self.series, 12, models)
        modified = self.series.copy()
        modified.iloc[-12:] += 1000
        _, changed, _ = benchmark(modified, 12, models)
        pd.testing.assert_frame_equal(predictions[list(models)], changed[list(models)])
        self.assertFalse(predictions["actual"].equals(changed["actual"]))

    def test_score_requires_matching_dates(self):
        dates = self.series.index[:2]
        actual = pd.Series([1, 3], index=dates)
        pred = pd.Series([0, 1], index=dates)
        self.assertAlmostEqual(score(actual, pred)["rmse_usd"], np.sqrt(2.5))
        self.assertEqual(score(actual, pred)["mae_usd"], 1.5)
        with self.assertRaisesRegex(ValueError, "same dates"):
            score(actual, pred.rename(index=lambda d: d + pd.Timedelta(days=1)))

    def test_missing_week_not_zero_imputed(self):
        sales = pd.DataFrame({"Store": [1, 1], "Dept": [1, 1],
                              "Date": self.series.index[[0, 2]], "Weekly_Sales": [2, 5]})
        with self.assertRaisesRegex(ValueError, "missing"):
            weekly_series(sales, 1, 1)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.sales = pd.DataFrame({"Store": [1, 1], "Dept": [1, 1],
                                   "Date": ["2010-02-05", "2010-02-12"],
                                   "Weekly_Sales": [3, -1], "IsHoliday": [False, True]})
        self.sales.to_csv(self.root / "train.csv", index=False)
        pd.DataFrame({"Store": [1], "Type": ["A"], "Size": [10]}).to_csv(
            self.root / "stores.csv", index=False)
        pd.DataFrame({"Store": [1, 1], "Date": self.sales.Date, "IsHoliday": self.sales.IsHoliday,
                      "MarkDown1": [None, 10]}).to_csv(self.root / "features.csv", index=False)

    def tearDown(self):
        self.temp.cleanup()

    def test_merge_preserves_rows_target_negatives_and_missing_features(self):
        output = merge_data(self.root)
        self.assertEqual(len(output), 2)
        self.assertEqual(output["Weekly_Sales"].tolist(), [3, -1])
        self.assertEqual(dataset_summary(output)["negative_net_sales_rows"], 1)
        self.assertTrue(pd.isna(output.loc[0, "MarkDown1"]))

    def test_duplicate_sales_rejected(self):
        pd.concat([self.sales, self.sales.iloc[[0]]]).to_csv(self.root / "train.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_sales(self.root)

    def test_duplicate_metadata_rejected(self):
        stores = pd.read_csv(self.root / "stores.csv")
        pd.concat([stores, stores]).to_csv(self.root / "stores.csv", index=False)
        with self.assertRaises(pd.errors.MergeError):
            merge_data(self.root)

    def test_holiday_disagreement_rejected(self):
        feat = pd.read_csv(self.root / "features.csv")
        feat.loc[0, "IsHoliday"] = True
        feat.to_csv(self.root / "features.csv", index=False)
        with self.assertRaisesRegex(ValueError, "holiday"):
            merge_data(self.root)


class VolatilityTests(unittest.TestCase):
    def test_weekly_aggregation_and_nonpositive_mean(self):
        dates = pd.date_range("2021-01-01", periods=2, freq="W-FRI")
        sales = pd.DataFrame({"Dept": [1, 1, 1, 1, 2, 2],
                              "Date": [dates[0], dates[0], dates[1], dates[1], *dates],
                              "Weekly_Sales": [10, 90, 90, 10, -5, 5]})
        result = department_volatility(sales).set_index("Dept")
        self.assertAlmostEqual(result.loc[1, "coefficient_of_variation"], 0.0)
        self.assertFalse(result.loc[1, "high_volatility_flag"])
        self.assertTrue(pd.isna(result.loc[2, "coefficient_of_variation"]))
        self.assertTrue(pd.isna(result.loc[2, "high_volatility_flag"]))


if __name__ == "__main__":
    unittest.main()
