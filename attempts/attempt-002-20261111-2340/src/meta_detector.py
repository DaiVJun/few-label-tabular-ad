"""Fixed source-trained three-expert score combiner; no target fitting or truth."""
import json
import numpy as np
import torch
torch.set_num_threads(4)
import lightgbm as lgb
from dual_score import ROOT,ATTEMPT
from meta_features import build
from src.baselines.run import predict,profiles
class HistoricalScoreDetector:
    def __init__(self):
        c=json.loads((ATTEMPT/"configs/selected-meta.json").read_text())
        self.model=lgb.Booster(model_file=str(ROOT/c["source_model"]))
        meta=json.loads((ROOT/c["source_model"]).with_name("metadata.json").read_text())
        self.indices=meta["variants"][c["primary"]]["feature_indices"]
        self.profiles=profiles()["methods"]
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def combine(self,native,pfn,teacher,n_context,n_features):
        # State features are excluded, so the unused slot can duplicate native exactly.
        x=build(native,pfn,native,teacher,n_context,n_features)
        return self.model.predict(x[:,self.indices],raw_score=True,num_threads=4)
    @torch.inference_mode()
    def detect(self,context,known_a,query):
        known=np.asarray(known_a)
        assert known.dtype.kind in "iu" and known.shape==(20,) and len(np.unique(known))==20
        assert 0<=known.min()<=known.max()<len(context)
        assert context.ndim==query.ndim==2 and context.shape[1]==query.shape[1] and len(query)>0
        assert np.isfinite(context).all() and np.isfinite(query).all()
        case=[{"known_a":known.tolist()}]
        n,p=[predict(context,query,case,self.profiles[m],"cuda")[0] for m in ["tabicl","tabpfn3"]]
        t=predict(context,query,[],self.profiles["tactic-noisy"],"cuda")
        return self.combine(n,p,t,len(context),context.shape[1])
