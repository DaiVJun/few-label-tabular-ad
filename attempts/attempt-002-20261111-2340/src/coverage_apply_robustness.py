"""Apply the fixed source robustness models without target truth or target fitting."""
import json,joblib
import numpy as np
import torch
torch.set_num_threads(4)
import lightgbm as lgb
from dual_score import ROOT,ATTEMPT,load_features,load_cases
from src.baselines.run import load_scores
from meta_features import build as score_features
from coverage_features import build as geometry_features
from coverage_detector import SCORE_COLUMNS,PositiveReferenceDetector
cfg=json.loads((ATTEMPT/"configs/coverage-confirmation-sources.json").read_text());protocol=cfg["protocol"]
dest=ROOT/"artifacts/models"/ATTEMPT.name/"coverage-robustness-v1";meta=json.loads((dest/"metadata.json").read_text())
models={v:(joblib.load(dest/(v+".joblib")) if m["kind"]=="linear" else lgb.Booster(model_file=str(dest/(v+".txt")))) for v,m in meta["variants"].items()}
selector=joblib.load(ROOT/"artifacts/models"/ATTEMPT.name/"coverage-selector-v1/selector.joblib")
primary=PositiveReferenceDetector()
for s in cfg["sources"]:
    name=s["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"coverage-score/confirmation"/protocol/name
    assert (out/"receipt.json").exists(),name
    if (out/"robustness-receipt.json").exists():continue
    x,q=load_features(protocol,name);cases=load_cases(protocol,name);n,p=[load_scores(protocol,name,m) for m in ["tabicl","tabpfn3"]]
    with np.load(out/"scores.npz",allow_pickle=False) as f:t=f["held-teacher"];expected=f["held-point"]
    values={v:[] for v in models};values.update({v:[] for v in ["task-selector","query-pool32","query-pool128","query-pool512"]});choices=[]
    for ci,c in enumerate(cases):
        a=np.asarray(c["known_a"]);base=score_features(n[ci],p[ci],n[ci],t[ci],len(x),x.shape[1])[:,SCORE_COLUMNS]
        geo=geometry_features(x,a,q)[:,:3];xx=np.column_stack([base,geo])
        assert np.array_equal(primary.model.predict(xx,raw_score=True,num_threads=4),expected[ci])
        for v,m in meta["variants"].items():
            use=xx[:,m.get("feature_indices",list(range(18)))]
            score=models[v][0].decision_function(models[v][1].transform(use)) if m["kind"]=="linear" else models[v].predict(use,raw_score=True,num_threads=4)
            values[v].append(score)
        qq=np.quantile(geo,[.25,.75],axis=0);task=np.r_[base[0,6:15],np.sort(geo,axis=0).mean(0),qq[1]-qq[0]]
        k=int(np.argmax(selector.predict(task[None,:])[0]));choices.append(k)
        values["task-selector"].append([n[ci],p[ci],t[ci],-geo[:,2]][k])
        order=np.random.default_rng(20261112+ci).permutation(len(q))
        for size in [32,128,512]:
            score=np.empty(len(q))
            for j in range(0,len(q),size):
                ids=order[j:j+size];part=score_features(n[ci,ids],p[ci,ids],n[ci,ids],t[ci,ids],len(x),x.shape[1])[:,SCORE_COLUMNS]
                score[ids]=primary.model.predict(np.column_stack([part,geo[ids]]),raw_score=True,num_threads=4)
            values["query-pool"+str(size)].append(score)
    np.savez_compressed(out/"robustness.npz",**{k:np.stack(v) for k,v in values.items()})
    (out/"robustness-receipt.json").write_text(json.dumps({"evaluation_read":False,"target_updates":0,
        "primary_unchanged":True,"variants":list(values),"selected_expert_indices":choices,
        "pool_control":"combiner-only query partition; all expert scores and point geometry fixed, not full end-to-end batch invariance"},indent=2)+"\n")
    print("COVERAGE_ROBUSTNESS_SEALED",name,flush=True)
