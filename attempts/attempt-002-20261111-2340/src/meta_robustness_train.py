"""Fit only historical-source robustness controls, without changing the frozen primary."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
torch.set_num_threads(4)
import lightgbm as lgb
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth
from meta_features import NAMES
sys.addaudithook(deny_truth)
cfg=json.loads((A/"configs/meta-plain-controls.json").read_text());sources=cfg["sources"]
data=ROOT/"artifacts/data/derived"/A.name/"meta-score-v1";ix=[i for i,n in enumerate(NAMES) if "state" not in n]
full=[]
for item in sources:
    p=data/"features"/item["protocol"]/item["dataset"]
    with np.load(p/"features.npz",allow_pickle=False) as f:x=f["X"]
    with np.load(data/"source-supervision"/item["protocol"]/item["dataset"]/"labels.npz",allow_pickle=False) as f:y=f["y"]
    full.append((x,y))
order=np.random.default_rng(20261112).permutation(len(sources))
conditions=[("source-seed13",20261113,67,100,True),("source-seed14",20261114,67,100,True),
    ("capacity50",20261112,67,50,True),("capacity200",20261112,67,200,True),
    ("unconstrained",20261112,67,100,False),("sources17",20261112,17,100,True),("sources34",20261112,34,100,True)]
dest=ROOT/"artifacts/models"/A.name/"meta-score-robustness-v1";dest.mkdir(parents=True,exist_ok=True);meta={};logs=[]
for variant,seed,count,trees,monotone in conditions:
    rows=[];labels=[];weights=[];chosen=sorted(order[:count])
    for sid in chosen:
        x,y=full[sid]
        for ci in range(len(x)):
            rng=np.random.default_rng(seed+sid*1000+ci)
            selected=np.r_[rng.choice(np.flatnonzero(y==1),min(128,int((y==1).sum())),replace=False),
                rng.choice(np.flatnonzero(y==0),min(128,int((y==0).sum())),replace=False)]
            yy=y[selected];w=np.where(yy==1,.5/(yy==1).sum(),.5/(yy==0).sum())/len(x)
            rows.append(x[ci,selected][:,ix]);labels.append(yy);weights.append(w)
    x=np.concatenate(rows);y=np.concatenate(labels);w=np.concatenate(weights);w*=len(w)/w.sum()
    params={**cfg["params"],"n_estimators":trees};start=time.monotonic()
    model=lgb.LGBMClassifier(objective="binary",**params,
        monotone_constraints=[1 if k<8 and monotone else 0 for k in ix])
    model.fit(x,y,sample_weight=w,feature_name=[NAMES[k] for k in ix]);model.booster_.save_model(str(dest/(variant+".txt")))
    meta[variant]={"feature_indices":ix,"base_offset":False}
    logs.append({"variant":variant,"sampling_seed":seed,"source_count":count,"source_names":[sources[s]["dataset"] for s in chosen],
        "requested_trees":trees,"actual_trees":model.booster_.current_iteration(),"monotone":monotone,
        "source_rows":len(y),"seconds":time.monotonic()-start,"target_updates":0})
    print("SOURCE_CONTROL",variant,round(time.monotonic()-start,2),flush=True)
(dest/"metadata.json").write_text(json.dumps({"variants":meta,"status":"explanatory controls only, primary unchanged"},indent=2)+"\n")
(A/"evidence/meta-robustness-fit-ledger.json").write_text(json.dumps({"prospective_metrics_used":False,"fits":logs},indent=2)+"\n")
