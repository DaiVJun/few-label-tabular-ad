"""Independent reuse of frozen tail and late unknown heads; copied interfaces only.

Inference interface follows route03 common.py and route09 predict.py at original-revision-omitted.
Late state operation follows route28 mixed_hook; supports partial vector strength.
No archive imports, historical caches, or other-attempt runtime paths.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import rankdata
import torch
from tabicl import TabICLClassifier

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth, load_features, load_cases, manifest
from src.baselines.run import run_dataset, profiles, identity
from src.baselines.foundation import tactic
from fusion import ranks

ATTEMPT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/"artifacts/models"/ATTEMPT.name
BASE=ROOT/"artifacts/models/tabicl-classifier-v2-20260212.ckpt"
sys.addaudithook(deny_truth)


def estimator(model=None, members=8, seed=20261107):
    est=TabICLClassifier(model_path=BASE,allow_auto_download=False,device="cuda",
        n_estimators=members,random_state=seed,kv_cache=True,batch_size=2,
        use_amp=False,use_fa3=False,n_jobs=1)
    if model is not None:
        est.model_=model
        est._load_model=lambda:None
    return est


def state_hook(module,args,output):
    if module.selection is None: return output
    labels=args[0]
    majority=((labels==1).sum(-1)>(labels==0).sum(-1)).to(labels.dtype)
    assert labels.ndim==2 and labels.shape[1]==len(module.selection)
    assert torch.all(labels[:,module.selection]==majority[:,None])
    if module.norm_match:
        center=((module.weight[:,0]+module.weight[:,1])*.5+module.bias)[None,None,:]
        target=module.strength*output+(1-module.strength)*center
        modified=output*(torch.linalg.vector_norm(target,dim=-1,keepdim=True)/torch.linalg.vector_norm(output,dim=-1,keepdim=True))
    else:
        modified=module.strength*output
        if module.center_offset:
            center=(module.weight[:,0]+module.weight[:,1])*.5+module.bias
            modified=modified+module.center_offset*center[None,None,:]
    return torch.where(module.selection[None,:,None],modified,output)


def load_model(name=None):
    est=estimator(members=1)
    est._resolve_device(); est._build_inference_config(); est._load_model()
    model=est.model_.cuda().eval()
    if name in ["zero-biased","native-state"]:
        enc=model.icl_predictor.y_encoder
        if name=="zero-biased":
            enc.register_parameter("u_token",torch.nn.Parameter(torch.zeros(enc.embed_dim,device="cuda")))
        enc.selection=None;enc.strength=1.;enc.center_offset=0.;enc.norm_match=False
        enc.register_forward_hook(state_hook)
    if name not in [None,"native-state"]:
        state=torch.load(ASSETS/(name+".pt"),map_location="cpu",weights_only=True)["state"]
        assert state.keys()=={n for n,_ in model.named_parameters() if n.startswith("icl_predictor")}
        assert not model.load_state_dict(state,strict=False).unexpected_keys
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def predict(model,x,q,known,mask=None,strength=1.,members=8,seed=20261107,center_offset=0.,norm_match=False):
    labels=np.zeros(len(x),dtype=int); labels[known]=1
    if hasattr(model.icl_predictor.y_encoder,"selection"):
        enc=model.icl_predictor.y_encoder
        enc.selection=None if mask is None else torch.as_tensor(mask,device="cuda")
        enc.strength=strength;enc.center_offset=center_offset;enc.norm_match=norm_match
        assert mask is None or not mask[known].any()
    est=estimator(model,members=members,seed=seed)
    est.fit(x,labels)
    keys=[(str(norm),tuple(xx),tuple(yy)) for norm,group in est.ensemble_generator_.ensemble_configs_.items() for xx,yy in group]
    assert len(keys)==len(set(keys))==members
    value=est.predict_proba(q)[:,1]
    model.clear_cache()
    return value


def teacher_scores(x,path=None,seed=20261108):
    if path is not None and path.exists():
        with np.load(path,allow_pickle=False) as f: return f["score"],f["fold"]
    order=np.random.default_rng(seed).permutation(len(x))
    folds=np.array_split(order,2)
    score=np.empty(len(x)); index=np.empty(len(x),dtype=int)
    for k,ids in enumerate(folds):
        score[ids]=tactic(x[folds[1-k]],x[ids],profiles()["methods"]["tactic-noisy"])
        index[ids]=k
    if path is not None:
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,score=score,fold=index)
    return score,index


def masks(known,teacher,folds,fraction=.2):
    u=np.setdiff1d(np.arange(len(teacher)),known); k=len(u)//5 if fraction==.2 else int(len(u)*fraction)
    rank=np.empty(len(teacher));rank.fill(np.nan)
    for j in range(2):
        ids=u[folds[u]==j]
        rank[ids]=(rankdata(teacher[ids],method="average")-.5)/len(ids)
    rng=np.random.default_rng(20261108)
    ties=rng.permutation(len(u))
    selected=u[np.lexsort((ties,-rank[u]))[:k]]
    random=rng.choice(u,k,replace=False)
    return {key:np.isin(np.arange(len(teacher)),ids) for key,ids in [("selected",selected),("random",random)]}


def combine(raw,native):
    rt={k:ranks(v) for k,v in raw.items()}
    n=ranks(native); t=rt["rank-tail"]
    result=dict(raw)
    result["tail-native"]=(t+n)/2
    for state in ["selected-zero","selected-half"]:
        result[state+"-native"]=(rt[state]+n)/2
    for suffix,component in [("zero","selected-zero"),("half","selected-half"),("random-zero","random-zero"),("random-half","random-half")]:
        result["dual-"+suffix]=(t+rt[component]+n)/3
    result["dual-no-native"]=(t+rt["selected-zero"])/2
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--panel",required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--allow-baseline-run",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config=json.loads((ATTEMPT/"configs/protocol.json").read_text())
    run=ROOT/"artifacts/runs"/ATTEMPT.name/"dual-evidence"/args.panel
    models={n:load_model(n) for n in ["rank-tail","zero-biased"]}
    for group in config["panels"][args.panel]:
        protocol=group["protocol"]
        for name in group["datasets"] or manifest(protocol)["datasets"]:
            if args.dataset and name!=args.dataset: continue
            path=run/protocol/name
            if (path/"receipt.json").exists():
                print("exists",protocol,name,flush=True);continue
            start=time.monotonic()
            x,q=load_features(protocol,name);cases=load_cases(protocol,name)
            native=run_dataset(protocol,name,config["baselines"],cache_only=not args.allow_baseline_run)["tabicl"]
            if args.smoke:
                base=load_model()
                current=predict(base,x,q,cases[0]["known_a"])
                error=float(np.abs(current-native[0]).max());assert error<1e-6,error
                enc=models["zero-biased"].icl_predictor.y_encoder
                labels=torch.tensor([[0.,0.,1.],[1.,1.,0.]],device="cuda")
                enc.selection=torch.tensor([True,False,False],device="cuda");enc.strength=.5
                original=enc.selection;enc.selection=None;before=enc(labels);enc.selection=original
                after=enc(labels);assert torch.equal(after[:,0],before[:,0]*.5) and torch.equal(after[:,1:],before[:,1:])
                print("SMOKE_PASS",name,error,flush=True)
                (ATTEMPT/"evidence/inference.json").write_text(json.dumps({"native_parity_max_error":error,"late_state_scaling_exact":True,"class_inversion":True,"evaluation_read":False})+"\n")
                return
            teacher,folds=teacher_scores(x,run/"teachers"/protocol/(name+".npz"))
            scores={n:[] for n in config["studies"]["dual-evidence"]["components"]}
            selected_masks=[]; random_masks=[]
            for case in cases:
                known=case["known_a"]; mm=masks(known,teacher,folds)
                selected_masks.append(mm["selected"]);random_masks.append(mm["random"])
                scores["rank-tail"].append(predict(models["rank-tail"],x,q,known))
                scores["zero-proxy"].append(predict(models["zero-biased"],x,q,known))
                for which in ["selected","random"]:
                    for label,strength in [("zero",0.),("half",.5)]:
                        scores[which+"-"+label].append(predict(models["zero-biased"],x,q,known,mm[which],strength))
            raw={k:np.stack(v) for k,v in scores.items()}
            values=combine(raw,native)
            assert all(v.shape==native.shape and np.isfinite(v).all() for v in values.values())
            path.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path/"scores.npz",**values)
            np.savez_compressed(path/"masks.npz",selected=np.stack(selected_masks),random=np.stack(random_masks))
            receipt={"protocol":protocol,"dataset":name,"cases":cases,"seconds":time.monotonic()-start,
                     "components":list(raw),"scored_contexts":len(cases)*len(raw),"target_updates":0,
                     "evaluation_read":False,"teacher_folds":2,"all_u_features_retained":True,
                     "native_identity":identity(protocol,name,"tabicl")}
            (path/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
            print("SCORED",name,round(receipt["seconds"],2),flush=True)


if __name__=="__main__": main()
