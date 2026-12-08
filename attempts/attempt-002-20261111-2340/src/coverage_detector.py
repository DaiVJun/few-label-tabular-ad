"""Fixed18-feature positive-reference ensemble; target input is exactly20A plus unlabeled data."""
import json
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(4)
import lightgbm as lgb
from dual_score import ROOT,ATTEMPT,tactic,profiles
from src.baselines.run import predict as predict_public
from meta_features import build as score_features,NAMES
from coverage_features import build as geometry_features,POINT
SCORE_COLUMNS=[i for i,n in enumerate(NAMES) if "state" not in n]
def teacher(context,known_a,query,mode="held",calibration=False):
    a=np.asarray(known_a);u=np.setdiff1d(np.arange(len(context)),a)
    h=pd.util.hash_pandas_object(pd.DataFrame(context),index=False).to_numpy()
    if mode=="held":
        ref=u[np.argsort(h[u],kind="stable")[:min(256,len(u)//3)]]
        support=np.setdiff1d(u,ref)
        packed=tactic(context[support],np.concatenate([context[a],context[ref],query]),profiles()["methods"]["tactic-noisy"])
        t=packed[20+len(ref):]
        if calibration:
            su=np.sort(packed[20:20+len(ref)]);sa=packed[:20]
            r=(np.searchsorted(su,sa,"left")+np.searchsorted(su,sa,"right"))/(2*len(su))
            return t,np.asarray([r.mean(),r.std(),np.mean(r>=.9)],dtype=np.float32)
        return t
    if mode=="positive":support=u
    elif mode=="random":
        remove=u[np.argsort(h[u],kind="stable")[:20]]
        support=np.setdiff1d(np.arange(len(context)),remove)
    else:raise ValueError(mode)
    return tactic(context[support],query,profiles()["methods"]["tactic-noisy"])
class PositiveReferenceDetector:
    def __init__(self):
        cfg=json.loads((ATTEMPT/"configs/selected-coverage.json").read_text())
        self.model=lgb.Booster(model_file=str(ROOT/cfg["model"]))
        assert self.model.feature_name()==[NAMES[i] for i in SCORE_COLUMNS]+POINT
        self.profiles=profiles()["methods"]
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def combine(self,context,known_a,query,native,pfn,held_teacher):
        base=score_features(native,pfn,native,held_teacher,len(context),context.shape[1])[:,SCORE_COLUMNS]
        point=geometry_features(context,np.asarray(known_a),query)[:,:3]
        return self.model.predict(np.column_stack([base,point]),raw_score=True,num_threads=4)
    @torch.inference_mode()
    def detect(self,context,known_a,query):
        a=np.asarray(known_a)
        assert a.dtype.kind in "iu" and a.shape==(20,) and len(np.unique(a))==20
        assert 0<=a.min()<=a.max()<len(context) and len(context)>40
        assert context.ndim==query.ndim==2 and context.shape[1]==query.shape[1] and len(query)>0
        assert np.isfinite(context).all() and np.isfinite(query).all()
        cases=[{"known_a":a.tolist()}]
        n,p=[predict_public(context,query,cases,self.profiles[m],"cuda")[0] for m in ["tabicl","tabpfn3"]]
        t=teacher(context,a,query)
        return self.combine(context,a,query,n,p,t)
