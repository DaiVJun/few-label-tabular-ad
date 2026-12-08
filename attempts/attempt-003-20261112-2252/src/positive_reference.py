"""Same20A cross-fitted positive-reference weighting, inspired by Elkan-Noto(KDD2008)Eq3."""
import numpy as np
from scipy.stats import rankdata
from teacher_support import profiles
from src.baselines.run import predict

def crossfit_reference(context,known):
 known=np.asarray(known);u=np.setdiff1d(np.arange(len(context)),known);rng=np.random.default_rng(20261108)
 af=np.array_split(rng.permutation(known),2);uf=np.array_split(rng.permutation(u),2)
 raw=np.zeros(len(context));ranks=np.zeros(len(context))
 for k in range(2):
  support=np.r_[af[1-k],uf[1-k]];held=np.r_[af[k],uf[k]]
  profile={**profiles()['methods']['tabicl'],'members':2,'seed':20261107+k}
  raw[held]=predict(context[support],context[held],[{'id':'same20A-held-positive','known_a':list(range(len(af[1-k])))}],profile,'cuda')[0]
  ranks[uf[k]]=(rankdata(raw[uf[k]],method='average')-.5)/len(uf[k])
 c=float(np.clip(raw[known].mean(),1e-6,1-1e-6));g=np.clip(raw,0,1-1e-6)
 weight=np.clip((1-c)/c*g/(1-g),0,1);weight[known]=0
 ties=np.random.default_rng(20261108).permutation(len(u));chosen=u[np.lexsort((ties,-ranks[u]))[:len(u)//5]]
 hard=np.isin(np.arange(len(context)),chosen)
 return raw,weight,hard,c

def vote_conditions(raw,weight,hard,outlier,known):
 u=np.setdiff1d(np.arange(len(raw)),known);raw=raw.copy();raw[known]=0
 shuffled=weight.copy();shuffled[u]=np.random.default_rng(20261112).permutation(weight[u])
 selected=weight*(weight>=.5);only=outlier&(weight<.5)
 return {'joint-raw-soft':(raw,1-raw),'joint-hard20':(hard.astype(float),1-hard.astype(float)-(outlier&~hard)),
  'reference-soft':(weight,1-weight),'reference-soft-outlier':(weight,(1-weight)*(~outlier)),
  'reference-selective':(selected,1-selected-only),'reference-shuffled':(shuffled,1-shuffled)}
