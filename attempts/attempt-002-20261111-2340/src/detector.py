"""Frozen native state diversity plus historical tail prior; one given 20A/0N."""
import numpy as np
import torch

from dual_score import load_model,teacher_scores,masks,predict
from ensemble import rank_mean


class PriorStateDetector:
    def __init__(self):
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.native=load_model("native-state")
        self.tail=load_model("rank-tail")

    @torch.inference_mode()
    def detect(self,context,known_a,query):
        known=np.asarray(known_a,dtype=int)
        assert known.shape==(20,) and len(np.unique(known))==20
        assert 0<=known.min()<=known.max()<len(context) and len(context)>40
        assert context.ndim==query.ndim==2 and context.shape[1]==query.shape[1]
        assert np.isfinite(context).all() and np.isfinite(query).all()
        teacher,fold=teacher_scores(context)
        mask=masks(known,teacher,fold)["selected"]
        native=predict(self.native,context,query,known)
        tail=predict(self.tail,context,query,known)
        half=predict(self.native,context,query,known,mask,.5)
        return rank_mean(native,tail,half)
