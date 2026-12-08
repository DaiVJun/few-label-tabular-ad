from project_paths import RUNS
"""Same20A conditional crossfit and 0A outlier masks, reusable by final detector and controlled scoring."""
import numpy as np
from scipy.stats import rankdata
from teacher_support import profiles,masks,teacher_scores
from src.baselines.run import predict

def conditional_scores(context,known,backbone_seed=20261107,fold_seed=20261108):
 known=np.asarray(known);u=np.setdiff1d(np.arange(len(context)),known)
 folds=np.array_split(np.random.default_rng(fold_seed).permutation(u),2);raw=np.zeros(len(context))
 for k,held in enumerate(folds):
  support=np.r_[known,folds[1-k]];profile={**profiles()["methods"]["tabicl"],"members":2,"seed":backbone_seed+k}
  raw[held]=predict(context[support],context[held],[{"id":"same-given20a","known_a":list(range(20))}],profile,"cuda")[0]
 return raw

def vote_masks(context,known,probability,outlier,fold,fold_seed=20261108):
 known=np.asarray(known);u=np.setdiff1d(np.arange(len(context)),known);ranks=np.zeros(len(context))
 groups=np.array_split(np.random.default_rng(fold_seed).permutation(u),2)
 for held in groups:ranks[held]=(rankdata(probability[held],method="average")-.5)/len(held)
 ties=np.random.default_rng(20261108).permutation(len(u));selected=u[np.lexsort((ties,-ranks[u]))[:len(u)//5]]
 conditional=np.isin(np.arange(len(context)),selected);unconditional=masks(known,outlier,fold)["selected"]
 assert not conditional[known].any() and not unconditional[known].any()
 return conditional,unconditional

def readout_values(conditional,unconditional,promotion=1.):
 positive=promotion*conditional.astype(float)
 negative=1-positive-(unconditional&~conditional)
 assert np.all(positive+negative<=1) and np.all(negative>=0)
 return positive,negative
