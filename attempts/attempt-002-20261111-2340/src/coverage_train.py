"""Whole-source grouped development of score/coverage information and training-condition balance."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch
torch.set_num_threads(4)
import lightgbm as lgb
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth
from src.baselines.run import load_scores
from meta_features import base_margin,NAMES
from coverage_features import POINT,GLOBAL
sys.addaudithook(deny_truth)
parser=argparse.ArgumentParser();parser.add_argument("--calibration",action="store_true");parser.add_argument("--calibration-ablations",action="store_true");args=parser.parse_args();args.calibration=args.calibration or args.calibration_ablations
config_name="meta-calibration-ablations.json" if args.calibration_ablations else ("meta-calibration-training.json" if args.calibration else "meta-coverage.json")
cfg=json.loads((A/"configs"/config_name).read_text());sources=cfg["sources"]
names=[n for n in NAMES if "state" not in n]+(["a_teacher_enrichment","a_teacher_rank_sd","a_teacher_high_fraction"] if args.calibration else [])+POINT+GLOBAL
width=len(names);study="calibration-ablation-score" if args.calibration_ablations else ("calibration-score" if args.calibration else "coverage-score")
supervision=ROOT/"artifacts/data/derived"/A.name/"meta-coverage-v1/source-supervision"
base=ROOT/"artifacts/data/derived"/A.name/("meta-calibration-v1" if args.calibration else "meta-coverage-v1");rows=[];ys=[];ws=[];groups=[];tasks=[];regs=[];offsets=[];data={}
for sid,item in enumerate(sources):
    protocol,name=item["protocol"],item["dataset"]
    with np.load(base/"features"/protocol/name/"features.npz",allow_pickle=False) as f:x,ids=f["X"],f["case_ids"]
    if args.calibration:
        with np.load(supervision.parent/"features"/protocol/name/"features.npz",allow_pickle=False) as f:geometry=f["X"][:,:,15:]
        x=np.concatenate([x,geometry],axis=2)
    with np.load(supervision/protocol/name/"labels.npz",allow_pickle=False) as f:y,regimes=f["y"],f["regimes"];assert np.array_equal(ids,f["case_ids"])
    n,p=[load_scores(protocol,name,m) for m in ["tabicl","tabpfn3"]];b=base_margin(n,p);data[sid]=(x,b,protocol,name)
    for ci in range(len(x)):
        rng=np.random.default_rng(20261112+sid*1000+ci);indices=np.r_[rng.choice(np.flatnonzero(y==1),min(128,int(y.sum())),replace=False),
            rng.choice(np.flatnonzero(y==0),min(128,int((y==0).sum())),replace=False)]
        yy=y[indices];w=np.where(yy==1,.5/(yy==1).sum(),.5/(yy==0).sum())
        rows.append(x[ci,indices]);ys.append(yy);ws.append(w);offsets.append(b[ci,indices])
        groups.append(np.full(len(indices),sid));tasks.append(np.full(len(indices),sid*100+ci));regs.append(np.repeat(regimes[ci],len(indices)))
x=np.concatenate(rows);y=np.concatenate(ys);w=np.concatenate(ws);g=np.concatenate(groups);task=np.concatenate(tasks);reg=np.concatenate(regs);b=np.concatenate(offsets)
def columns(v):
    if args.calibration:
        if v=="held-point":return list(range(15))+list(range(18,21))
        if v=="held-full":return list(range(15))+list(range(18,30))
        if v=="calibrated-no-teacher":return [i for i in range(21) if "teacher" not in names[i]]
        if v.startswith("held-"):return list(range(15))
        if v.startswith("calibrated-point"):return list(range(21))
        if v=="calibrated-full":return list(range(30))
        return list(range(18))
    if v.startswith("score-"):return list(range(15))
    if v=="coverage-global":return list(range(15))+list(range(18,27))
    if v=="coverage-point":return list(range(18))
    return list(range(27))
def fit(v,mask):
    balanced=not v.endswith("-uniform");weights=w[mask].copy();gg=g[mask];tt=task[mask];rr=reg[mask]
    # All condition counts below exclude held sources, including their hidden type annotations.
    for sid in np.unique(gg):
        if not balanced:
            hit=gg==sid;weights[hit]/=len(np.unique(tt[hit]))
        else:
            for r in np.unique(rr):
                hit=(gg==sid)&(rr==r)
                if hit.any():weights[hit]/=len(np.unique(gg[rr==r]))*len(np.unique(tt[hit]))
    weights*=len(weights)/weights.sum();ix=columns(v);start=time.monotonic()
    model=lgb.LGBMClassifier(objective="binary",**cfg["params"],monotone_constraints=[1 if k<6 else 0 for k in ix])
    kwargs={"init_score":b[mask]} if v=="coverage-residual" else {}
    model.fit(x[mask][:,ix],y[mask],sample_weight=weights,feature_name=[names[i] for i in ix],**kwargs)
    return model.booster_,ix,{"variant":v,"training_sources":len(np.unique(gg)),"sample_rows":int(mask.sum()),"actual_trees":model.booster_.current_iteration(),
        "balanced":balanced,"seconds":time.monotonic()-start,"held_source_labels_or_regime_counts_used":False}
folds=np.array_split(np.random.default_rng(20261112).permutation(len(sources)),5);logs=[]
for fi,held in enumerate(folds):
    mask=~np.isin(g,held);result={sid:{} for sid in held}
    for v in cfg["variants"]:
        model,ix,row=fit(v,mask);row["fold"]=fi;logs.append(row)
        for sid in held:
            xx,bb,protocol,name=data[sid]
            result[sid][v]=model.predict(xx.reshape(-1,width)[:,ix],raw_score=True,num_threads=4).reshape(xx.shape[:2])+(bb if v=="coverage-residual" else 0)
        print("COVERAGE_CV",fi,v,round(row["seconds"],2),flush=True)
    for sid in held:
        xx,bb,protocol,name=data[sid];out=ROOT/"artifacts/runs"/A.name/(study+"/cross-source")/protocol/name
        out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",**result[sid])
        (out/"receipt.json").write_text(json.dumps({"whole_source_and_every_A_held_out":True,"fold":fi,"target_updates":0,"evaluation_read":False,"development_only":True})+"\n")
dest=ROOT/"artifacts/models"/A.name/(study+"-v1");dest.mkdir(parents=True,exist_ok=True);metadata={}
for v in cfg["variants"]:
    model,ix,row=fit(v,np.ones(len(g),dtype=bool));row["fold"]="all-historical";logs.append(row)
    model.save_model(str(dest/(v+".txt")));metadata[v]={"feature_indices":ix,"base_offset":v=="coverage-residual"}
(dest/"metadata.json").write_text(json.dumps({"source_config":"configs/"+config_name,"source_count":len(sources),"feature_names":names,"variants":metadata},indent=2)+"\n")
(A/("evidence/"+study+"-fit-ledger.json")).write_text(json.dumps({"source_count":len(sources),"task_count":len(np.unique(task)),"sample_rows":len(y),"fits":logs,
 "no_neural_backbone_updates":True,"source_types_used_only_for_training_weights":True,"target_updates":0},indent=2)+"\n")
print("COVERAGE_TRAINING_COMPLETE",len(sources),len(np.unique(task)),len(logs))
