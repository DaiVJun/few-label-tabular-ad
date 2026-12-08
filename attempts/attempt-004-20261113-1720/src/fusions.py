"""Label-free,query-batch marginal/rank diagnostics;not fitted on evaluation labels."""
import numpy as np
from scipy.stats import rankdata

def percentile(x):return (rankdata(x,method='average')-.5)/len(x)
def quantile_match(source,target):return np.quantile(target,percentile(source),method='linear')
def combine(r,anchors):
 out={'only':r}
 for name,s in anchors.items():
  out[name]=.5*r.astype(float)+.5*s.astype(float)
  out[name+'-rank']=.5*percentile(r)+.5*percentile(s)
 return out
