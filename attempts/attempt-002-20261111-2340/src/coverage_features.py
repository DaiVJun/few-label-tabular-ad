"""Feature-only coverage landmarks from the current given20A and unlabeled rows."""
import numpy as np
import pandas as pd
POINT=["q_to_a","q_to_u","q_a_u_ratio"]
GLOBAL=["a_pair_spread","a_pair_iqr","a_loo_radius","a_loo_radius90","u_to_a","u_to_a90","a_coverage50","a_coverage90","a_to_u"]
def distances(x,y):
    return np.sqrt(np.maximum((x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T,0)/x.shape[1])
def build(context,known_a,query):
    known=np.asarray(known_a);assert known.shape==(20,) and len(np.unique(known))==20
    n,d=context.shape;r=np.empty_like(context,dtype=float);q=np.empty_like(query,dtype=float)
    for j in range(d):
        v=np.sort(context[:,j])
        for xx,out in [(context,r),(query,q)]:
            out[:,j]=(np.searchsorted(v,xx[:,j],"left")+np.searchsorted(v,xx[:,j],"right"))/(2*n)
    aa=r[known];u=r[~np.isin(np.arange(n),known)]
    # Content hashes only choose a deterministic unlabeled background sample; no labels/IDs.
    h=pd.util.hash_pandas_object(pd.DataFrame(u),index=False).to_numpy()
    u=u[np.argsort(h,kind="stable")[:min(256,len(u))]]
    a_pair=distances(aa,aa);u_pair=distances(u,u)
    a_values=a_pair[np.triu_indices(len(aa),1)];u_values=u_pair[np.triu_indices(len(u),1)]
    np.fill_diagonal(a_pair,np.inf);np.fill_diagonal(u_pair,np.inf)
    a_loo=a_pair.min(1);u_loo=u_pair.min(1);u_a=distances(u,aa).min(1);a_u=distances(aa,u).min(1)
    eps=np.finfo(np.float32).eps;radius=np.median(u_loo)+eps;spread=np.median(u_values)+eps
    qa=distances(q,aa).min(1);qu=distances(q,u).min(1)
    point=np.column_stack([np.log1p(qa/radius),np.log1p(qu/radius),np.log1p(qa/(qu+eps))])
    glob=np.r_[np.log1p(np.median(a_values)/spread),np.log1p(np.diff(np.quantile(a_values,[.25,.75]))[0]/spread),
        np.log1p(np.median(a_loo)/radius),np.log1p(np.quantile(a_loo,.9)/radius),
        np.log1p(np.median(u_a)/radius),np.log1p(np.quantile(u_a,.9)/radius),
        np.mean(u_a<=np.median(a_loo)),np.mean(u_a<=np.quantile(a_loo,.9)),np.log1p(np.median(a_u)/radius)]
    result=np.column_stack([point,np.tile(glob,(len(q),1))]).astype(np.float32)
    assert result.shape==(len(query),len(POINT)+len(GLOBAL)) and np.isfinite(result).all()
    return result
