"""Matched historical-supervised whole-task selector, as an explanatory control."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth
from src.baselines.run import load_scores
from meta_features import NAMES
sys.addaudithook(deny_truth)
cfg=json.loads((A/"configs/meta-stacking.json").read_text());sources=cfg["sources"]
methods=["tabicl","tabpfn3","tactic-noisy"];cols=[i for i,n in enumerate(NAMES) if i>=8 and "state" not in n]
metrics=pd.read_csv(A/"results/meta-score/cross-source/by-case.csv")
metrics=metrics[metrics.method.isin(methods)].pivot(index=["protocol","dataset","case"],columns="method",values="global_ap")
rows=[];values=[];weights=[];groups=[];records=[]
for sid,s in enumerate(sources):
    p=ROOT/"artifacts/data/derived"/A.name/"meta-score-v1/features"/s["protocol"]/s["dataset"]/"features.npz"
    with np.load(p,allow_pickle=False) as f:x,ids=f["X"],f["case_ids"]
    for ci,ident in enumerate(ids):
        rows.append(x[ci,0,cols]);values.append(metrics.loc[(s["protocol"],s["dataset"],str(ident)),methods].to_numpy())
        weights.append(1/len(ids));groups.append(sid);records.append((s,ci,str(ident)))
x=np.stack(rows);y=np.stack(values);w=np.asarray(weights);g=np.asarray(groups);result=np.empty_like(y)
folds=np.array_split(np.random.default_rng(20261112).permutation(len(sources)),5)
def fit(mask):
    model=RandomForestRegressor(n_estimators=100,max_depth=3,min_samples_leaf=4,random_state=20261112,n_jobs=4)
    return model.fit(x[mask],y[mask],sample_weight=w[mask])
for held in folds:
    mask=~np.isin(g,held);model=fit(mask);result[~mask]=model.predict(x[~mask])
for sid,s in enumerate(sources):
    ids=np.flatnonzero(g==sid);base=[load_scores(s["protocol"],s["dataset"],m) for m in methods];scores=[];chosen=[]
    for i in ids:
        ci=records[i][1];k=int(np.argmax(result[i]));v=base[k];scores.append(v if v.ndim==1 else v[ci]);chosen.append(methods[k])
    out=ROOT/"artifacts/runs"/A.name/"meta-score/selector-cross-source"/s["protocol"]/s["dataset"];out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"scores.npz",score=np.stack(scores))
    (out/"receipt.json").write_text(json.dumps({"whole_source_held_out":True,"selected":chosen,"training_labels":"historical source AP, derived from the same55,823unique query labels"})+"\n")
model=fit(np.ones(len(g),dtype=bool));dest=ROOT/"artifacts/models"/A.name/"meta-score-selector-v1";dest.mkdir(parents=True,exist_ok=True)
joblib.dump(model,dest/"selector.joblib")
(dest/"metadata.json").write_text(json.dumps({"indices":cols,"features":[NAMES[i] for i in cols],"experts":methods,"source_count":67,"task_count":len(x),"target_updates":0},indent=2)+"\n")
(A/"evidence/meta-selector-fit-ledger.json").write_text(json.dumps({"fits":6,"trees_per_fit":100,"max_depth":3,"minimum_leaf_tasks":4,"same_historical_supervision_cost":True,
 "all_A_cases_whole_source_grouped":True,"status":"matched task selector; not original MetaOD factorization/302model reproduction; primary unchanged"},indent=2)+"\n")
print("TASK_SELECTOR_FIXED",len(x),len(sources),len(cols))
