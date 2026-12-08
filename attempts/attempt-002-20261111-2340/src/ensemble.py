"""Fixed structural alternatives; all weights equal and shared across tasks."""
import numpy as np
from scipy.stats import rankdata


def rank_mean(*scores):
    total=sum((2*rankdata(s,axis=-1,method="average")).astype(np.int64) for s in scores)
    return (total-len(scores))/(2*len(scores)*scores[0].shape[-1])


def combinations(native,tail,half,proxy,random,zero,global_dose,native_half,native_random):
    result={"dual-half":rank_mean(native,tail,half),"dual-proxy":rank_mean(native,tail,proxy),
        "dual-global-dose":rank_mean(native,tail,global_dose),"dual-native-half":rank_mean(native,tail,native_half),
        "dual-prob":np.stack([native,tail,half]).astype(float).mean(0),"dual-random-half":rank_mean(native,tail,random),
        "dual-zero":rank_mean(native,tail,zero),"tail-native":rank_mean(native,tail),"half-native":rank_mean(native,half),
        "tail-half":rank_mean(tail,half),"tail-prob-native":np.stack([native,tail]).astype(float).mean(0),
        "native-state-pair":rank_mean(native,native_half),"tail-native-state":rank_mean(tail,native_half),
        "native-duplicated":rank_mean(native,tail,native),
        "dual-native-random-half":rank_mean(native,tail,native_random)}
    return result
