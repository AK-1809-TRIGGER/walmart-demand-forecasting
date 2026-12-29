"""Expanding-origin retrospective evaluation on complete nonoverlapping weekly folds."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .data import DATA_DIR, ROOT, load_sales
from .forecasting import MODELS, benchmark, chronological_split, weekly_series

SCOPES = {"all_stores": (None, None), "store_1_dept_1": (1, 1)}

def expanding_origin(series, initial_train_weeks=107, horizon=12, models=MODELS):
    """Each fit uses only its expanding training prefix; exclude incomplete tail.

    Previous held-out weeks can enter later training prefixes. Report arithmetic
    mean of fold errors, not a pooled RMSE or future-sales accuracy guarantee.
    """
    for value, name in ((initial_train_weeks,"initial_train_weeks"),(horizon,"horizon")):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    models=tuple(models)
    if not models or len(set(models))!=len(models) or not set(models)<=set(MODELS):
        raise ValueError("Models must be a nonempty unique subset of supported models.")
    if initial_train_weeks+horizon>len(series):
        raise ValueError("Not enough weekly observations for one complete holdout.")
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("All source targets must be finite.")
    chronological_split(series,horizon)
    metric_frames,prediction_frames=[],[]
    for fold,start in enumerate(range(initial_train_weeks,len(series)-horizon+1,horizon),1):
        metrics,predictions,split=benchmark(series.iloc[:start+horizon],horizon,models)
        metric_frames.append(metrics.assign(fold=fold,**split))
        prediction_frames.append(predictions.reset_index().melt(id_vars=["Date","actual"],value_vars=list(models),var_name="model",value_name="prediction").assign(fold=fold))
    fold_metrics=pd.concat(metric_frames,ignore_index=True)
    fold_predictions=pd.concat(prediction_frames,ignore_index=True)
    summary=fold_metrics.groupby("model",sort=False,as_index=False).agg(
        folds=("fold","nunique"),holdout_points=("holdout_weeks","sum"),
        mean_fold_rmse_usd=("rmse_usd","mean"),mean_fold_mae_usd=("mae_usd","mean"))
    return fold_metrics,fold_predictions,summary

def evaluate_scopes(sales,scopes=tuple(SCOPES),initial_train_weeks=107,horizon=12,models=MODELS):
    scopes=tuple(scopes)
    if not scopes or len(set(scopes))!=len(scopes) or not set(scopes)<=set(SCOPES):
        raise ValueError("Scopes must be a nonempty unique subset of supported scopes.")
    collection=[[],[],[]]
    for label in scopes:
        results=expanding_origin(weekly_series(sales,*SCOPES[label]),initial_train_weeks,horizon,models)
        for frames,table in zip(collection,results):
            frames.append(table.assign(scope=label))
    return tuple(pd.concat(frames,ignore_index=True) for frames in collection)

def write_reports(output_dir,tables,metadata):
    """New directory only; preserve existing reports and publish manifest last."""
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=False)
    hashes={}
    for name,table in zip(("fold_metrics.csv","fold_predictions.csv","mean_fold_metrics.csv"),tables,strict=True):
        path=output_dir/name
        table.to_csv(path,index=False,float_format="%.10g")
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (output_dir/"manifest.json").write_text(json.dumps({**metadata,"artifact_sha256":hashes},indent=2)+"\n",encoding="utf-8")
    return output_dir

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DATA_DIR)
    parser.add_argument("--scope",choices=("both",*SCOPES),default="both")
    parser.add_argument("--initial-train-weeks",type=int,default=107)
    parser.add_argument("--horizon",type=int,default=12)
    parser.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    parser.add_argument("--output-dir",type=Path,default=None,help="New run directory; never overwrite")
    args=parser.parse_args(argv)
    scopes=tuple(SCOPES) if args.scope=="both" else (args.scope,)
    output=args.output_dir or ROOT/"reports"/"generated"/("backtest_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if output.exists() or output.is_symlink(): parser.error("Output directory already exists; supply a new directory.")
    tables=evaluate_scopes(load_sales(args.data_dir),scopes,args.initial_train_weeks,args.horizon,args.models)
    fold_metrics,_,summary=tables
    metadata={"method":"expanding origin, full nonoverlapping held-out blocks","summary":"arithmetic mean of per-fold RMSE and MAE; not pooled RMSE",
        "initial_train_weeks":args.initial_train_weeks,"horizon_weeks":args.horizon,"models":list(args.models),"scopes":list(scopes),
        "fold_counts":fold_metrics.groupby("scope")["fold"].nunique().to_dict(),"last_evaluated_date_by_scope":fold_metrics.groupby("scope")["holdout_last"].max().to_dict()}
    write_reports(output,tables,metadata)
    print(summary.to_string(index=False))
    print("Reports:",output)

if __name__=="__main__": main()
