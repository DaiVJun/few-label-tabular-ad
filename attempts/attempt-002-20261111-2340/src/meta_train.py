"""Source-supervised development only; folds exclude entire sources and all their A cases."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch
torch.set_num_threads(4)  # supplies the locked environment's existing OpenMP runtime
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth
from src.baselines.run import load_scores
from meta_features import NAMES,base_margin
sys.addaudithook(deny_truth)
A=Path(__file__).resolve().parents[1];RUN=ROOT/"artifacts/runs"/A.name/"meta-score"
parser=argparse.ArgumentParser();parser.add_argument("--plain-controls",action="store_true");parser.add_argument("--minimal-controls",action="store_true");args=parser.parse_args()
CV="cross-source-minimal" if args.minimal_controls else ("cross-source-plain" if args.plain_controls else "cross-source")
LEDGER="meta-minimal-fit-ledger.json" if args.minimal_controls else ("meta-plain-fit-ledger.json" if args.plain_controls else "meta-fit-ledger.json")
DATA=ROOT/"artifacts/data/derived"/A.name/"meta-score-v1"
config=json.loads((A/("configs/meta-minimal-controls.json" if args.minimal_controls else ("configs/meta-plain-controls.json" if args.plain_controls else "configs/meta-stacking.json"))).read_text());sources=config["sources"]
variants=config["variants"]
def columns(variant):
    if variant.startswith("minimal-") or variant=="linear-no-state":
        ix=[i for i,n in enumerate(NAMES) if "state" not in n]
        if variant=="minimal-foundations":ix=[i for i in ix if "teacher" not in NAMES[i]]
        if variant=="minimal-point":ix=[i for i in ix if i<8]
        if variant=="minimal-norank":ix=[i for i in ix if not NAMES[i].startswith("rank_")]
        if variant=="minimal-nologit":ix=[i for i in ix if not NAMES[i].startswith("logit_")]
        return ix
    if variant in ["no-state","plain-no-state"]:return [i for i,n in enumerate(NAMES) if "state" not in n]
    if variant in ["no-teacher","plain-no-teacher"]:return [i for i,n in enumerate(NAMES) if "teacher" not in n]
    if variant in ["point","plain-point"]:return list(range(8))
    if variant in ["logit-only","plain-logit-only"]:return list(range(4,8))+[18,19]
    return list(range(len(NAMES)))
rows=[];ys=[];weights=[];permuted=[];permuted_weights=[];groups=[];offsets=[];full_data={};sample_rows=[]
for sid,item in enumerate(sources):
    protocol,name=item["protocol"],item["dataset"]
    with np.load(DATA/"features"/protocol/name/"features.npz",allow_pickle=False) as f:X=f["X"];ids=f["case_ids"]
    with np.load(DATA/"source-supervision"/protocol/name/"labels.npz",allow_pickle=False) as f:y=f["y"]
    n,p=[load_scores(protocol,name,m) for m in ["tabicl","tabpfn3"]]
    b=base_margin(n,p)
    assert np.array_equal(rankdata((n.astype(float)+p.astype(float))*.5,axis=1),rankdata(b,axis=1))
    assert X.shape[:2]==b.shape==(len(ids),len(y))
    full_data[sid]=(X,b,protocol,name)
    for ci,case_id in enumerate(ids):
        rng=np.random.default_rng(20261112+sid*1000+ci)
        index=np.r_[rng.choice(np.flatnonzero(y==1),min(128,int((y==1).sum())),replace=False),
                    rng.choice(np.flatnonzero(y==0),min(128,int((y==0).sum())),replace=False)]
        yy=y[index];w=np.where(yy==1,.5/(yy==1).sum(),.5/(yy==0).sum())/len(ids)
        perm=rng.permutation(len(index))
        rows.append(X[ci,index]);ys.append(yy);weights.append(w)
        permuted.append(yy[perm]);permuted_weights.append(w[perm])
        offsets.append(b[ci,index]);groups.append(np.full(len(index),sid))
        sample_rows.append({"dataset":name,"case":str(case_id),"sampled_rows":len(index),"sampled_positive":int(yy.sum()),"source_id":sid})
X=np.concatenate(rows);Y=np.concatenate(ys);W=np.concatenate(weights);YP=np.concatenate(permuted);WP=np.concatenate(permuted_weights)
G=np.concatenate(groups);B=np.concatenate(offsets)
order=np.random.default_rng(20261112).permutation(len(sources));folds=np.array_split(order,5);fitlog=[]
def fit(variant,mask):
    ix=columns(variant);y=YP[mask] if variant.endswith("permuted") else Y[mask]
    w=(WP[mask] if variant.endswith("permuted") else W[mask]).copy();w*=len(w)/w.sum()
    xx=X[mask][:,ix];start=time.monotonic()
    if variant.startswith("linear"):
        scaler=StandardScaler().fit(xx,sample_weight=w)
        model=LogisticRegression(C=1.,max_iter=1000,random_state=20261112).fit(scaler.transform(xx),y,sample_weight=w)
        result=(model,scaler);trees=0
    else:
        model=lgb.LGBMClassifier(objective="binary",**config["params"],
            monotone_constraints=[1 if k<8 else 0 for k in ix])
        kwargs={} if (variant.startswith("plain-") or variant.startswith("minimal-")) else {"init_score":B[mask]}
        model.fit(xx,y,sample_weight=w,feature_name=[NAMES[k] for k in ix],**kwargs)
        result=model.booster_;trees=result.current_iteration()
    return result,ix,{"variant":variant,"sample_rows":int(mask.sum()),"sources":int(len(np.unique(G[mask]))),
                     "features":len(ix),"seconds":time.monotonic()-start,"actual_boosting_rounds":trees,
                     "historical_labels":"permuted within each sampled task with matching weight/label pairs" if variant.endswith("permuted") else "true binary query labels"}
def predict(model,variant,ix,xx,b):
    shape=xx.shape[:-1];xx=xx.reshape(-1,len(NAMES))[:,ix]
    if variant.startswith("linear"):result=model[0].decision_function(model[1].transform(xx))
    else:
        result=model.predict(xx,raw_score=True,num_threads=4)
        if not (variant.startswith("plain-") or variant.startswith("minimal-")):result=result+b.reshape(-1)
    assert np.isfinite(result).all()
    return result.reshape(shape)
for fi,validation in enumerate(folds):
    mask=~np.isin(G,validation);assert set(G[mask]).isdisjoint(set(validation))
    scores={sid:{} for sid in validation}
    for variant in variants:
        model,ix,log=fit(variant,mask);log["fold"]=fi;fitlog.append(log)
        for sid in validation:
            xx,b,protocol,name=full_data[sid]
            scores[sid][variant]=predict(model,variant,ix,xx,b)
        print("META_FOLD",fi,variant,round(log["seconds"],2),flush=True)
    for sid in validation:
        xx,b,protocol,name=full_data[sid];out=RUN/CV/protocol/name;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"scores.npz",**scores[sid])
        (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"fold":fi,"evaluation_read":False,
            "target_updates":0,"training_sources":[sources[j]["dataset"] for j in range(len(sources)) if j not in validation],
            "whole_source_and_every_A_case_excluded_from_training":True,"status":"grouped development prediction, not final independent qualification"})+"\n")
    (A/"evidence"/LEDGER).write_text(json.dumps({"status":"cross-source development running","fits":fitlog},indent=2)+"\n")
dest=ROOT/"artifacts/models"/A.name/("meta-score-minimal-v1" if args.minimal_controls else ("meta-score-plain-v1" if args.plain_controls else "meta-score-v1"));dest.mkdir(parents=True,exist_ok=True)
meta={}
for variant in variants:
    model,ix,log=fit(variant,np.ones(len(G),dtype=bool));log["fold"]="all-historical";fitlog.append(log)
    if variant.startswith("linear"):joblib.dump(model,dest/(variant+".joblib"))
    else:model.save_model(str(dest/(variant+".txt")))
    meta[variant]={"feature_indices":ix,"feature_names":[NAMES[k] for k in ix],"base_offset":not variant.startswith("linear") and not (variant.startswith("plain-") or variant.startswith("minimal-"))}
    print("META_FINAL",variant,round(log["seconds"],2),flush=True)
(dest/"metadata.json").write_text(json.dumps({"source_config":"configs/meta-minimal-controls.json" if args.minimal_controls else ("configs/meta-plain-controls.json" if args.plain_controls else "configs/meta-stacking.json"),"feature_names":NAMES,"variants":meta,
    "source_count":len(sources),"target_updates":0,"score":"raw combiner margin, not a calibrated target anomaly probability"},indent=2)+"\n")
(A/"evidence"/LEDGER).write_text(json.dumps({"status":"development fits complete; independent confirmation pending","sample_rows":len(Y),
    "source_count":len(sources),"task_count":len(sample_rows),"base_logit_rank_identity_on_all_sources":True,"fits":fitlog,"task_sampling":sample_rows},indent=2)+"\n")
print("META_TRAINING_COMPLETE",len(Y),len(sources),len(fitlog),flush=True)
