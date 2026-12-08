"""Label-free score features for a source-trained, fixed ensemble."""
import numpy as np
from scipy.stats import rankdata
EXPERTS=["native","pfn","state","teacher"]
NAMES=[prefix+"_"+m for prefix in ["rank","logit","mean","iqr"] for m in EXPERTS]+["state_disagreement","family_disagreement","a_fraction","log_features"]
def build(native,pfn,state,teacher,n_context,n_features):
    values=np.stack([native,pfn,state,teacher],axis=1).astype(float)
    assert values.ndim==2 and len(values)>0 and np.isfinite(values).all()
    assert values.min()>=0 and values.max()<=1
    n=len(values);rank2=(2*rankdata(values,axis=0,method="average")).astype(np.int64)
    rank=(rank2-1)/(2*n)
    eps=np.finfo(np.float32).eps;clipped=np.clip(values,eps,1-eps)
    logit=np.log(clipped)-np.log1p(-clipped)
    ordered=np.sort(values,axis=0)
    mean=ordered.mean(0);q=np.quantile(ordered,[.25,.75],axis=0)
    globals=np.r_[mean,q[1]-q[0],np.abs(rank2[:,2]-rank2[:,0]).sum()/(2*n*n),
                  np.abs(rank2[:,1]-rank2[:,0]).sum()/(2*n*n),20/n_context,np.log1p(n_features)]
    result=np.column_stack([rank,logit,np.tile(globals,(n,1))]).astype(np.float32)
    assert result.shape==(n,len(NAMES)) and np.isfinite(result).all()
    return result

def base_margin(native,pfn):
    p=.5*native.astype(float)+.5*pfn.astype(float)
    eps=np.finfo(float).eps;p=np.clip(p,eps,1-eps)
    return np.log(p)-np.log1p(-p)
