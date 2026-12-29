"""Regression coverage for malformed inputs and calendar boundaries."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.data import load_sales
from src.forecasting import chronological_split, forecast_model, score

class InputValidationTests(unittest.TestCase):
    def setUp(self):
        self.series = pd.Series(np.arange(70.0), index=pd.date_range("2023-01-06", periods=70, freq="W-FRI"))

    def test_score_rejects_nan(self):
        with self.assertRaises(ValueError):
            score(pd.Series([np.nan, 1], index=self.series.index[:2]), self.series[:2])

    def test_score_rejects_empty(self):
        with self.assertRaises(ValueError):
            score(self.series[:0], self.series[:0])

    def test_score_rejects_duplicate_dates(self):
        duplicate = pd.concat([self.series[:1], self.series[:1]])
        with self.assertRaises(ValueError):
            score(duplicate, duplicate)

    def test_score_rejects_numeric_overflow(self):
        with self.assertRaises(ValueError):
            score(pd.Series([1e308], index=self.series.index[:1]), pd.Series([-1e308], index=self.series.index[:1]))

    def test_split_rejects_missing_week(self):
        with self.assertRaises(ValueError):
            chronological_split(self.series.drop(self.series.index[1]))

    def test_forecast_rejects_noncontiguous_future(self):
        last = self.series.index[-1]
        with self.assertRaises(ValueError):
            forecast_model("seasonal_naive_52", self.series, pd.DatetimeIndex([last + pd.Timedelta(days=14), last + pd.Timedelta(days=28)]))

    def test_forecast_rejects_unsorted_future(self):
        last = self.series.index[-1]
        with self.assertRaises(ValueError):
            forecast_model("naive_last", self.series, pd.DatetimeIndex([last + pd.Timedelta(days=14), last - pd.Timedelta(days=7)]))

    def test_forecast_rejects_gap_after_training(self):
        with self.assertRaises(ValueError):
            forecast_model("naive_last", self.series, pd.DatetimeIndex([self.series.index[-1] + pd.Timedelta(days=14)]))

    def test_load_sales_rejects_infinite_target(self):
        frame = pd.DataFrame({"Store":[1,1], "Dept":[1,1], "Date":self.series.index[:2], "Weekly_Sales":[1,float("inf")], "IsHoliday":[False,False]})
        with patch("src.data.pd.read_csv", return_value=frame), self.assertRaises(ValueError):
            load_sales()

    def test_load_sales_rejects_non_friday(self):
        frame = pd.DataFrame({"Store":[1,1], "Dept":[1,1], "Date":self.series.index[:2] + pd.Timedelta(days=1), "Weekly_Sales":[1,2], "IsHoliday":[False,False]})
        with patch("src.data.pd.read_csv", return_value=frame), self.assertRaises(ValueError):
            load_sales()

if __name__ == "__main__":
    unittest.main()
