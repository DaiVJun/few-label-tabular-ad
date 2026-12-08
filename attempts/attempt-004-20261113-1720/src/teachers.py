"""Same20A joint crossfit;TC/PFN replace only the teacher backbone/members."""
import gc
import torch
import numpy as np
from model_calls import make

def reference(context,query,known,kind,members):
 known=np.asarray(known);u=np.setdiff1d(np.arange(len(context)),known);rng=np.random.default_rng(20261108)
 af=np.array_split(rng.permutation(known),2);uf=np.array_split(rng.permutation(u),2);raw=np.zeros(len(context));queries=[]
 for k in range(2):
  support=np.r_[af[1-k],uf[1-k]];held=np.r_[af[k],uf[k]];labels=np.zeros(len(support),dtype=int);labels[:len(af[1-k])]=1
  model=make(kind,members,20261107+k);model.fit(context[support],labels)
  raw[held]=model.predict_proba(context[held])[:,1]
  # Separate call keeps method's held scoring identical to original,without appending query rows.
  queries.append(model.predict_proba(query)[:,1]);del model;gc.collect();torch.cuda.empty_cache()
 c=float(np.clip(raw[known].mean(),1e-6,1-1e-6));g=np.clip(raw,0,1-1e-6);w=np.clip((1-c)/c*g/(1-g),0,1);w[known]=0
 positive=w*(w>=.5)
 return {'raw':raw,'weight':w,'positive':positive,'c':c,'query':np.mean(queries,axis=0)}
