"""24-member native budget as three supported fixed eight-view ensembles."""
import numpy as np
from dual_score import predict

SEEDS=[20261107,20261108,20261109]


def predict24(model,context,query,known):
    return np.stack([predict(model,context,query,known,members=8,seed=s) for s in SEEDS]).astype(float).mean(0)
