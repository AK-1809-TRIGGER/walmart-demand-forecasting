import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np,pandas as pd
from src.backtest import expanding_origin,evaluate_scopes,write_reports
BASELINES=("mean_train","naive_last","seasonal_naive_52")
class BacktestTests(unittest.TestCase):
    def setUp(self): self.series=pd.Series(np.arange(143.0),index=pd.date_range("2020-01-03",periods=143,freq="W-FRI"))
    def evaluate(self,series=None): return expanding_origin(self.series if series is None else series,107,12,BASELINES)
    def test_three_expanding_disjoint_origins(self):
        m,p,s=self.evaluate()
        self.assertEqual(len(m),9); self.assertEqual(len(p),108)
        self.assertEqual(m.groupby("fold")["train_weeks"].first().tolist(),[107,119,131])
        self.assertTrue((m.train_last<m.holdout_first).all()); self.assertEqual(p.Date.nunique(),36)
        self.assertEqual(p.groupby("Date")["fold"].nunique().max(),1)
        self.assertTrue((s.folds==3).all()); self.assertTrue((s.holdout_points==36).all())
    def test_baselines_use_each_training_prefix(self):
        _,p,_=self.evaluate()
        for fold,start in enumerate((107,119,131),1):
            wide=p.loc[p.fold==fold].pivot(index="Date",columns="model",values="prediction")
            np.testing.assert_allclose(wide.mean_train,self.series.iloc[:start].mean())
            np.testing.assert_allclose(wide.naive_last,self.series.iloc[start-1])
            np.testing.assert_allclose(wide.seasonal_naive_52,self.series.iloc[start-52:start-40])
    def test_first_fold_immune_to_holdout_and_future_changes(self):
        _,p,_=self.evaluate(); changed=self.series.copy(); changed.iloc[107:]+=10**9
        _,q,_=self.evaluate(changed); cols=["fold","Date","model","prediction"]
        pd.testing.assert_frame_equal(p.loc[p.fold==1,cols],q.loc[q.fold==1,cols])
        self.assertFalse(p.loc[p.fold==1,"actual"].equals(q.loc[q.fold==1,"actual"]))
        self.assertFalse(p.loc[p.fold==2,"prediction"].equals(q.loc[q.fold==2,"prediction"]))
    def test_summary_is_mean_fold_not_pooled(self):
        m,p,s=self.evaluate()
        for row in s.itertuples():
            f=m.loc[m.model==row.model]
            self.assertAlmostEqual(row.mean_fold_rmse_usd,f.rmse_usd.mean()); self.assertAlmostEqual(row.mean_fold_mae_usd,f.mae_usd.mean())
        q=p.loc[p.model=="mean_train"]; pooled=np.sqrt(np.mean((q.actual-q.prediction)**2))
        self.assertNotAlmostEqual(pooled,s.loc[s.model=="mean_train","mean_fold_rmse_usd"].item())
    def test_incomplete_tail_not_evaluated(self):
        _,p,_=expanding_origin(self.series.iloc[:-1],107,12,BASELINES)
        self.assertEqual(p.Date.nunique(),24); self.assertEqual(p.Date.max(),self.series.index[130])
    def test_invalid_inputs(self):
        for kw in ({"initial_train_weeks":0},{"initial_train_weeks":-1},{"initial_train_weeks":True},{"horizon":0},{"horizon":1.5},{"initial_train_weeks":140},{"models":()},{"models":("naive_last","naive_last")},{"models":("unknown",)}):
            with self.subTest(kw=kw),self.assertRaises(ValueError): expanding_origin(self.series,**kw)
        bad=self.series.copy(); bad.iloc[-1]=np.nan
        with self.assertRaises(ValueError): self.evaluate(bad)
        with self.assertRaises(ValueError): self.evaluate(self.series.drop(self.series.index[10]))
    def test_two_scope_outputs(self):
        dates=self.series.index
        a=pd.DataFrame({"Store":1,"Dept":1,"Date":dates,"Weekly_Sales":self.series.values})
        b=pd.DataFrame({"Store":2,"Dept":1,"Date":dates,"Weekly_Sales":self.series.values*2})
        m,p,s=evaluate_scopes(pd.concat([a,b]),models=BASELINES)
        self.assertEqual(len(m),18); self.assertEqual(len(p),216); self.assertEqual(len(s),6)
        q=p.pivot(index=["Date","model"],columns="scope",values="prediction")
        np.testing.assert_allclose(q.all_stores,q.store_1_dept_1*3)
    def test_output_is_write_once_and_hashes_match(self):
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)/"new_run"; write_reports(target,self.evaluate(),{"method":"test"})
            manifest=json.loads((target/"manifest.json").read_text()); self.assertEqual(len(manifest["artifact_sha256"]),3)
            for name,digest in manifest["artifact_sha256"].items(): self.assertEqual(hashlib.sha256((target/name).read_bytes()).hexdigest(),digest)
            with self.assertRaises(FileExistsError): write_reports(target,self.evaluate(),{"method":"overwrite"})
