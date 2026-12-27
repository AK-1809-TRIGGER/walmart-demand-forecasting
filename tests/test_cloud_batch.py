"""Offline tests: no provider account, credentials, API or paid resource."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import pandas as pd

from src.artifact_store import parse_destination, upload_reports
from src.batch import digest, run_batch


class ArtifactUploadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.run = Path(self.tmp.name) / "test-run"
        self.run.mkdir()
        (self.run / "metrics.csv").write_text("model,rmse\nmean,1.0\n")
        (self.run / "manifest.json").write_text("{}\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_destination_rejects_ambiguous_paths(self):
        for bad in ("https://bucket/prefix", "gs://bucket", "gs://u@bucket/prefix",
                    "s3://bucket/../private", "s3://bucket/prefix?q=1",
                    "gs://bucket/prefix#x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_destination(bad)

    def test_s3_uses_write_once_and_manifest_last(self):
        mock = Mock()
        sent = []
        def capture(**kwargs):
            sent.append((kwargs["Bucket"], kwargs["Key"], kwargs["IfNoneMatch"],
                         kwargs["Body"].read()))
        mock.put_object.side_effect = capture
        result = upload_reports(self.run, "s3://private-bucket/walmart", client=mock)
        self.assertEqual(result, "s3://private-bucket/walmart/test-run/")
        self.assertEqual([item[:3] for item in sent],
                         [("private-bucket", "walmart/test-run/metrics.csv", "*"),
                          ("private-bucket", "walmart/test-run/manifest.json", "*")])

    def test_gcs_uses_generation_precondition_and_manifest_last(self):
        mock = Mock()
        sent = []
        def blob(key):
            obj = Mock()
            obj.upload_from_filename.side_effect = (
                lambda path, **kwargs: sent.append((key, kwargs["if_generation_match"],
                                                    Path(path).name)))
            return obj
        mock.bucket.return_value.blob.side_effect = blob
        self.assertEqual(upload_reports(self.run, "gs://private-bucket/walmart", client=mock),
                         "gs://private-bucket/walmart/test-run/")
        self.assertEqual(sent, [("walmart/test-run/metrics.csv", 0, "metrics.csv"),
                                ("walmart/test-run/manifest.json", 0, "manifest.json")])

    def test_failed_upload_never_publishes_completion_marker(self):
        mock = Mock()
        mock.put_object.side_effect = IOError("simulated upload failure")
        with self.assertRaises(IOError):
            upload_reports(self.run, "s3://private-bucket/walmart", client=mock)
        self.assertEqual(mock.put_object.call_count, 1)
        self.assertNotIn("manifest.json", mock.put_object.call_args.kwargs["Key"])

    def test_incomplete_run_rejected(self):
        (self.run / "manifest.json").unlink()
        with self.assertRaises(ValueError):
            upload_reports(self.run, "s3://private-bucket/walmart", client=Mock())


class BatchTests(unittest.TestCase):
    def test_batch_isolates_run_and_records_verified_artifact_hashes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            dates = pd.date_range("2020-01-03", periods=65, freq="W-FRI")
            sales = pd.DataFrame({"Store": 1, "Dept": 1, "Date": dates,
                                  "IsHoliday": False, "Weekly_Sales": range(1, 66)})
            sales.to_csv(data / "train.csv", index=False)
            pd.DataFrame({"Store": [1], "Type": ["A"], "Size": [100]}).to_csv(
                data / "stores.csv", index=False)
            sales[["Store", "Date", "IsHoliday"]].to_csv(data / "features.csv", index=False)
            models = ("mean_train", "naive_last", "seasonal_naive_52")
            output = run_batch(data, root / "reports", run_id="test-run", models=models)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(len(manifest["reports"]), 9)
            self.assertEqual(manifest["inputs"]["train.csv"], digest(data / "train.csv"))
            for name, info in manifest["reports"].items():
                path = output / name
                self.assertEqual(info["bytes"], path.stat().st_size)
                self.assertEqual(info["sha256"], digest(path))
            with self.assertRaises(FileExistsError):
                run_batch(data, root / "reports", run_id="test-run", models=models)
            with self.assertRaises(ValueError):
                run_batch(data, root / "reports", run_id="../escape", models=models)


if __name__ == "__main__":
    unittest.main()
