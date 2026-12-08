"""Source-side robustness controls for the frozen18-field detector; no target metrics."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch
torch.set_num_threads(4)
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth
from meta_features import NAMES
from coverage_features import POINT
sys.addaudithook(deny_truth)
parser=argparse.ArgumentParser();parser.add_argument("--feature-ablations",action="store_true");args=parser.parse_args()
cfg=json.loads((A/"configs/meta-coverage.json").read_text());sources=cfg["sources"];names=[n for n in NAMES if "state" not in n]+POINT
data=ROOT/"artifacts/data/derived"/A.name;full=[]
for s in sources:
    p,n=s["protocol"],s["dataset"]
    with np.load(data/"meta-calibration-v1/features"/p/n/"features.npz",allow_pickle=False) as f:x=f["X"][:,:,:15]
    with np.load(data/"meta-coverage-v1/features"/p/n/"features.npz",allow_pickle=False) as f:x=np.concatenate([x,f["X"][:,:,15:18]],axis=2)
    with np.load(data/"meta-coverage-v1/source-supervision"/p/n/"labels.npz",allow_pickle=False) as f:y,r=f["y"],f["regimes"]
    full.append((x,y,r))
order=np.random.default_rng(20261112).permutation(77)
conditions=[("source-reproduction",20261112,77,100,True),("source-seed13",20261113,77,100,True),("source-seed14",20261114,77,100,True),
    ("capacity50",20261112,77,50,True),("capacity200",20261112,77,200,True),("unconstrained",20261112,77,100,False),
    ("sources17",20261112,17,100,True),("sources38",20261112,38,100,True),("linear",20261112,77,0,False)]
if args.feature_ablations:conditions=[("no-ranks",20261112,77,100,True),("no-logits",20261112,77,100,True),("no-task-stats",20261112,77,100,True)]
dest=ROOT/"artifacts/models"/A.name/"coverage-robustness-v1";dest.mkdir(parents=True,exist_ok=True);meta=json.loads((dest/"metadata.json").read_text())["variants"] if args.feature_ablations else {};logs=[]
primary=lgb.Booster(model_file=str(ROOT/json.loads((A/"configs/selected-coverage.json").read_text())["model"]))
for variant,seed,count,trees,mono in conditions:
    chosen=sorted(order[:count]);reg_sources={r:sum(r in set(full[sid][2]) for sid in chosen) for r in np.unique(np.concatenate([full[sid][2] for sid in chosen]))}
    rows=[];labels=[];weights=[]
    for sid in chosen:
        x,y,r=full[sid]
        for ci in range(len(x)):
            rng=np.random.default_rng(seed+sid*1000+ci)
            idx=np.r_[rng.choice(np.flatnonzero(y==1),min(128,int(y.sum())),replace=False),rng.choice(np.flatnonzero(y==0),min(128,int((y==0).sum())),replace=False)]
            yy=y[idx];w=np.where(yy==1,.5/(yy==1).sum(),.5/(yy==0).sum())/(reg_sources[r[ci]]*int((r==r[ci]).sum()))
            rows.append(x[ci,idx]);labels.append(yy);weights.append(w)
    x=np.concatenate(rows);y=np.concatenate(labels);w=np.concatenate(weights);w*=len(w)/w.sum();start=time.monotonic()
    ix=[i for i in range(18) if not ((variant=="no-ranks" and i<3) or (variant=="no-logits" and 3<=i<6) or (variant=="no-task-stats" and 6<=i<15))]
    x=x[:,ix]
    if variant=="linear":
        scaler=StandardScaler().fit(x,sample_weight=w)
        model=LogisticRegression(C=1.,max_iter=1000,random_state=20261112).fit(scaler.transform(x),y,sample_weight=w)
        joblib.dump((model,scaler),dest/"linear.joblib")
    else:
        model=lgb.LGBMClassifier(objective="binary",**{**cfg["params"],"n_estimators":trees},monotone_constraints=[1 if i<6 and mono else 0 for i in ix])
        model.fit(x,y,sample_weight=w,feature_name=[names[i] for i in ix]);model=model.booster_
        if variant=="source-reproduction":
            error=float(np.abs(model.predict(x,raw_score=True)-primary.predict(x,raw_score=True)).max())
            assert error==0,error
        else:model.save_model(str(dest/(variant+".txt")))
    logs.append({"variant":variant,"sampling_seed":seed,"sources":count,"source_names":[sources[s]["dataset"] for s in chosen],"rows":len(y),
        "trees":trees,"monotone":mono,"seconds":time.monotonic()-start,"target_updates":0})
    if variant!="source-reproduction":meta[variant]={"kind":"linear" if variant=="linear" else "lightgbm","features":len(ix),"feature_indices":ix}
    print("COVERAGE_SOURCE_CONTROL",variant,flush=True)
(dest/"metadata.json").write_text(json.dumps({"variants":meta,"feature_names":names,"primary_unchanged":True},indent=2)+"\n")
(A/("evidence/coverage-feature-ablations-fit-ledger.json" if args.feature_ablations else "evidence/coverage-robustness-fit-ledger.json")).write_text(json.dumps({"fits":logs,"primary_training_reproduced_exactly_on_all_sampled_rows":not args.feature_ablations,"prospective_metrics_used":False},indent=2)+"\n")
