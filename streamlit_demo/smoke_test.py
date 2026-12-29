"""Run from repository root: python -m unittest streamlit_demo.smoke_test."""
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard_interactions(self):
        at = AppTest.from_file(
            str(Path(__file__).with_name("app.py")), default_timeout=20
        ).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Real-world problem" in x.value for x in at.subheader))
        self.assertTrue(any("training-only baselines" in x.value for x in at.markdown))
        self.assertTrue(any("notebooks/walmart.ipynb" in x.value for x in at.markdown))
        self.assertTrue(any("stockout labels" in x.value for x in at.caption))
        self.assertTrue(any(x.value == "421,570" for x in at.metric))
        evidence = {x.label: x.value for x in at.metric}
        self.assertEqual(evidence["Mean fold RMSE reduction"], "9.54%")
        self.assertEqual(evidence["Mean fold MAE reduction"], "18.18%")
        self.assertEqual(evidence["Held-out Fridays per scope"], "36")
        self.assertTrue(any("historical, not future accuracy" in x.value for x in at.caption))
        self.assertTrue(any(x.value == "$1,079,794.30" for x in at.metric))
        self.assertTrue(any(x.value == "Rolling-origin reliability check" for x in at.subheader))
        rolling = [d.value for d in at.dataframe if "Mean fold RMSE (USD)" in d.value.columns]
        self.assertEqual(len(rolling), 1)
        self.assertEqual(len(rolling[0]), 5)
        self.assertAlmostEqual(rolling[0]["Mean fold RMSE (USD)"].min(), 1742031.38, delta=.02)
        at.selectbox[0].set_value("Store 1 / Dept 1").run()
        self.assertFalse(at.exception)
        self.assertTrue(any(x.value == "$1,776.66" for x in at.metric))
        # The top panel explicitly remains the aggregate historical comparison.
        self.assertEqual({x.label: x.value for x in at.metric}["Mean fold RMSE reduction"], "9.54%")
        rolling = [d.value for d in at.dataframe if "Mean fold RMSE (USD)" in d.value.columns]
        self.assertEqual(len(rolling), 1)
        self.assertAlmostEqual(rolling[0]["Mean fold RMSE (USD)"].min(), 4582.86, delta=.02)
        self.assertIn("Download all rolling-origin fold metrics (CSV)", [e.label for e in at.get("download_button")])
        at.multiselect[0].set_value([]).run()
        self.assertFalse(at.exception)
        at.radio[0].set_value("MAE").run()
        self.assertFalse(at.exception)
        at.radio[1].set_value("Holiday weeks only").run()
        self.assertFalse(at.exception)
        at.slider[1].set_value(4.0).run()
        self.assertFalse(at.exception)
        at.slider[2].set_value(100).run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()

