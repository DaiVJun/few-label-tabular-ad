"""Apply prespecified historical robustness heads without opening target truth."""
import json,joblib
import numpy as np
import torch
torch.set_num_threads(4)
import lightgbm as lgb
from dual_score import ROOT,ATTEMPT,load_features
from src.baselines.run import load_scores
from meta_features import build
from meta_detector import HistoricalScoreDetector
primary=HistoricalScoreDetector()
cfg=json.loads((ATTEMPT/"configs/meta-confirmation-sources.json").read_text());protocol=cfg["protocol"]
dest=ROOT/"artifacts/models"/ATTEMPT.name/"meta-score-robustness-v1"
metadata=json.loads((dest/"metadata.json").read_text())
selector_path=ROOT/"artifacts/models"/ATTEMPT.name/"meta-score-selector-v1"
selector=joblib.load(selector_path/"selector.joblib")
selector_meta=json.loads((selector_path/"metadata.json").read_text())
models={v:lgb.Booster(model_file=str(dest/(v+".txt"))) for v in metadata["variants"]}
for s in cfg["sources"]:
    name=s["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"meta-score/confirmation"/protocol/name
    assert (out/"receipt.json").exists(),name
    if (out/"robustness-receipt.json").exists():continue
    x,q=load_features(protocol,name);n,p,t=[load_scores(protocol,name,m) for m in ["tabicl","tabpfn3","tactic-noisy"]]
    values={v:[] for v in models};values["task-selector"]=[];choices=[]
    for size in [32,128,512]:values["query-pool"+str(size)]=[]
    for ci in range(len(n)):
        xx=build(n[ci],p[ci],n[ci],t,len(x),x.shape[1])
        order=np.random.default_rng(20261112+ci).permutation(len(q))
        for size in [32,128,512]:
            result=np.empty(len(q))
            for ids in [order[j:j+size] for j in range(0,len(q),size)]:
                result[ids]=primary.combine(n[ci,ids],p[ci,ids],t[ids],len(x),x.shape[1])
            values["query-pool"+str(size)].append(result)
        best=int(np.argmax(selector.predict(xx[0,selector_meta["indices"]][None,:])[0]))
        values["task-selector"].append([n[ci],p[ci],t][best]);choices.append(selector_meta["experts"][best])
        for v,m in metadata["variants"].items():
            values[v].append(models[v].predict(xx[:,m["feature_indices"]],raw_score=True,num_threads=4))
    np.savez_compressed(out/"robustness.npz",**{v:np.stack(z) for v,z in values.items()})
    (out/"robustness-receipt.json").write_text(json.dumps({"evaluation_read":False,"target_updates":0,
        "variants":list(values),"selected_experts":choices,"pool_control":"combiner-only query partition; raw expert predictions fixed; not full end-to-end query-batch invariance","main_model_unchanged":True})+"\n")
    print("ROBUSTNESS_SEALED",name,flush=True)
