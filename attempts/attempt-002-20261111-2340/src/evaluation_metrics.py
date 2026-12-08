"""Offline metrics; hidden labels remain outside data loaders and baseline fitters."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(truth, score):
    return {"ap": float(average_precision_score(truth, score)),
            "auroc": float(roc_auc_score(truth, score))}


def anomaly_metrics(truth, score, query_type, covered_types=()):
    result = binary_metrics(truth, score)
    parts = {}
    for kind in np.unique(query_type[np.asarray(truth) == 1]):
        keep = (truth == 0) | (query_type == kind)
        parts[kind] = average_precision_score((query_type == kind)[keep], score[keep])
    covered = [value for kind, value in parts.items() if kind in covered_types]
    outside = [value for kind, value in parts.items() if kind not in covered_types]
    return {"global_ap": result["ap"], "auroc": result["auroc"],
            "covered_ap": float(np.mean(covered)) if covered else float("nan"),
            "outside_ap": float(np.mean(outside)) if outside else float("nan")}
