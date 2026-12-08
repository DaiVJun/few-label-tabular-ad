"""Matched whole-task expert selection with the same77historical sources."""
from pathlib import Path
import json,sys
import numpy as np
import torch
torch.set_num_threads(4)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import average_precision_score
import joblib
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth
from src.baselines.run import load_scores
sys.addaudithook(deny_truth)
cfg=json.loads((A/"configs/meta-coverage.json").read_text());sources=cfg["sources"];base=ROOT/"artifacts/data/derived"/A.name
experts=["tabicl","tabpfn3","held-teacher","positive-affinity"];rows=[];labels=[];groups=[];regimes=[]
for sid,s in enumerate(sources):
    p,n=s["protocol"],s["dataset"]
    with np.load(base/"meta-calibration-v1/features"/p/n/"features.npz",allow_pickle=False) as f:x,t=f["X"],f["teacher"]
    with np.load(base/"meta-coverage-v1/features"/p/n/"features.npz",allow_pickle=False) as f:geo=f["X"][:,:,15:18]
    with np.load(base/"meta-coverage-v1/source-supervision"/p/n/"labels.npz",allow_pickle=False) as f:y,r=f["y"],f["regimes"]
    nscore,pscore=[load_scores(p,n,m) for m in experts[:2]]
    for ci in range(len(x)):
        g=geo[ci];q=np.quantile(g,[.25,.75],axis=0)
        rows.append(np.r_[x[ci,0,6:15],np.sort(g,axis=0).mean(0),q[1]-q[0]])
        labels.append([average_precision_score(y,v) for v in [nscore[ci],pscore[ci],t[ci],-geo[ci,:,2]]])
        groups.append(sid);regimes.append(r[ci])
x=np.stack(rows);y=np.stack(labels);g=np.asarray(groups);r=np.asarray(regimes);logs=[]
def fit(mask):
    weights=np.ones(mask.sum());gg,rr=g[mask],r[mask]
    for sid in np.unique(gg):
        for regime in np.unique(rr):
            hit=(gg==sid)&(rr==regime)
            if hit.any():weights[hit]/=len(np.unique(gg[rr==regime]))*hit.sum()
    model=RandomForestRegressor(n_estimators=100,max_depth=3,min_samples_leaf=4,random_state=20261112,n_jobs=4)
    logs.append({"sources":len(np.unique(gg)),"historical_tasks":int(mask.sum()),"target_updates":0})
    return model.fit(x[mask],y[mask],sample_weight=weights)
pred=np.empty_like(y)
for held in np.array_split(np.random.default_rng(20261112).permutation(77),5):
    mask=~np.isin(g,held);model=fit(mask);pred[~mask]=model.predict(x[~mask])
dest=ROOT/"artifacts/models"/A.name/"coverage-selector-v1";dest.mkdir(parents=True,exist_ok=True)
joblib.dump(fit(np.ones(len(g),dtype=bool)),dest/"selector.joblib")
(dest/"metadata.json").write_text(json.dumps({"experts":experts,"feature_count":15,"source_count":77,
 "features":"9scoretask statistics plus mean/IQR of3positive-reference geometry fields","same_source_regime_balance":True},indent=2)+"\n")
(A/"evidence/coverage-selector-fit-ledger.json").write_text(json.dumps({"fits":logs,"same_historical_query_labels":61524,
 "status":"matched task-selector control, not originalMetaOD algorithm reproduction","prospective_metrics_used":False},indent=2)+"\n")
np.savez_compressed(dest/"development-predictions.npz",predicted_ap=pred,source_ids=g)
print("COVERAGE_TASK_SELECTOR_FIXED",len(x),len(experts),flush=True)
