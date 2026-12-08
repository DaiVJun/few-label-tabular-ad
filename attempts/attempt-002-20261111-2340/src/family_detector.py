"""Frozen binary soft-state detector; one task supplies exactly20 anomalous labels."""
import numpy as np
import torch
from dual_score import load_model,predict,profiles
from src.baselines.run import predict as predict_public

class FamilyStateDetector:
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
        assert context.ndim==query.ndim==2 and context.shape[1]==query.shape[1] and len(query)>0
        assert np.isfinite(context).all() and np.isfinite(query).all()
        u=~np.isin(np.arange(len(context)),known)
        ordinary=predict(self.native,context,query,known)
        state=predict(self.native,context,query,known,u,.5,center_offset=.5)
        pfn=predict_public(context,query,[{"known_a":known.tolist()}],self.pfn_profile,"cuda")[0]
        return .25*ordinary.astype(float)+.25*state.astype(float)+.5*pfn.astype(float)
