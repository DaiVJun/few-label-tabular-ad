"""Batch anomaly scoring from one given 20A+U, with no target parameter updates."""
import numpy as np
import torch

from dual_score import load_model,teacher_scores,masks,predict,profiles
from ensemble import rank_mean
from src.baselines.run import predict as predict_public


class FoundationStateDetector:
    def __init__(self):
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.native=load_model("native-state")
        self.pfn_profile=profiles()["methods"]["tabpfn3"]

    @torch.inference_mode()
    def detect(self,context,known_a,query):
        known=np.asarray(known_a)
        assert known.dtype.kind in "iu" and known.shape==(20,) and len(np.unique(known))==20
        assert 0<=known.min()<=known.max()<len(context) and len(context)>40
        assert context.ndim==query.ndim==2 and context.shape[1]==query.shape[1] and len(query)>1
        assert np.isfinite(context).all() and np.isfinite(query).all()
        teacher,fold=teacher_scores(context)
        selection=masks(known,teacher,fold)["selected"]
        native=predict(self.native,context,query,known)
        state=predict(self.native,context,query,known,selection,.5)
        pfn=predict_public(context,query,[{"known_a":known.tolist()}],self.pfn_profile,"cuda")[0]
        return rank_mean(native,pfn,state)
