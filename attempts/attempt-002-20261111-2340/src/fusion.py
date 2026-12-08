"""Fixed score-level combinations; no labels or dataset-specific settings."""
import numpy as np
from scipy.stats import rankdata


def ranks(score):
    return (rankdata(score, axis=-1, method="average") - 0.5) / score.shape[-1]


def candidates(scores):
    first, second = scores["tabicl"], scores["tabpfn3"]
    native = np.stack([ranks(first), ranks(second)])
    teacher = np.broadcast_to(scores["tactic-noisy"], first.shape)
    three = np.concatenate([native, ranks(teacher)[None]])
    return {"native-prob": (first + second) / 2,
            "native-rank": native.mean(axis=0),
            "native-tail": -np.log1p(-native).mean(axis=0),
            "tri-rank": three.mean(axis=0),
            "tri-tail": -np.log1p(-three).mean(axis=0),
            "tri-max": three.max(axis=0)}
