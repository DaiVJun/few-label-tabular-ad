"""Only the label-free teacher and masks needed by this method, extracted from the source attempt.

Source: attempts/attempt-002-20261111-2340/src/dual_score.py at original-revision-omitted.
Historical trained heads, label-state hooks, and their CLI are deliberately excluded.
"""
import sys
import numpy as np
from scipy.stats import rankdata
from project_paths import ROOT, PROJECT, RUNS
sys.path.insert(0, str(ROOT))
from src.data.benchmark import deny_truth, load_features, load_cases
from src.baselines.run import run_dataset, profiles
from src.baselines.foundation import tactic
sys.addaudithook(deny_truth)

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
