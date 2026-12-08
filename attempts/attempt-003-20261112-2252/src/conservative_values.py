"""Keep conditional positive evidence fixed while testing the strength of0Anegative withdrawal."""
import numpy as np

def conditions(weight,outlier,known):
 u=np.ones(len(weight),dtype=bool);u[known]=False;selected=(weight>=.5)&u;positive=weight*selected;low=u&~selected
 dose=outlier*low*weight;random=dose.copy();random[low]=np.random.default_rng(20261113).permutation(dose[low]);uniform=np.zeros(len(weight))
 if low.any():uniform[low]=dose.sum()/low.sum()
 assert np.isclose(dose.sum(),random.sum()) and np.isclose(dose.sum(),uniform.sum())
 return {'no-outlier':(positive,1-positive),'conditional-outlier':(positive,1-positive-dose),'random-conditional-outlier':(positive,1-positive-random),'uniform-conditional-outlier':(positive,1-positive-uniform),'hard-outlier':(positive,1-positive-outlier*low)}
