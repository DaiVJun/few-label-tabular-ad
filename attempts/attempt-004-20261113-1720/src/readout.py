"""Final V from attempt003 atoriginal-revision-omitted;fit outside outer inference_mode,original q/k andpostprocess.
Built with PriorLabs-TabPFN. Source license:sources/software/tabpfn-8.1.0-LICENSE.txt.
Only requested readout member count is varied;all oldweights remain unchanged.
"""
import gc
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from tabpfn.architectures.tabpfn_v3 import ManyClassDecoder,_chunked_class_attention
from model_calls import make

@contextmanager
def final_values(positive,negative,known):
 original=ManyClassDecoder.forward
 known=np.asarray(known);positive=np.asarray(positive);negative=np.asarray(negative)
 assert len(known)==20 and positive.shape==negative.shape and np.isfinite(positive).all() and np.isfinite(negative).all()
 assert (positive>=0).all() and (negative>=0).all() and (positive+negative<=1.00000001).all()
 assert (positive[known]==0).all() and (negative[known]==1).all()
 def forward(self,train_embeddings,test_embeddings,targets):
  b,m,e=test_embeddings.shape
  if m==0:return original(self,train_embeddings,test_embeddings,targets)
  n=train_embeddings.shape[1];assert n==len(positive)
  a=torch.zeros(n,dtype=torch.bool,device=targets.device);a[known]=True
  pos=targets[:,known[0]].long()
  assert torch.all((targets.long()==pos[:,None])==a[None,:]) and torch.all((targets==0)|(targets==1))
  q=self.q_projection(test_embeddings);k=self.k_projection(train_embeddings.to(q.dtype))
  v=F.one_hot(targets.long(),num_classes=self.max_num_classes).to(q.dtype).contiguous()
  pp=torch.as_tensor(positive,device=q.device,dtype=q.dtype);nn=torch.as_tensor(negative,device=q.device,dtype=q.dtype)
  for j in range(b):
   v[j,:,1-int(pos[j])]*=nn
   v[j,:,int(pos[j])]+=pp
  q=q.view(b,m,self.num_heads,self.head_dim).contiguous();k=k.view(b,n,self.num_heads,self.head_dim).contiguous()
  v=v.unsqueeze(2).expand(-1,-1,self.num_heads,-1).contiguous()
  output=_chunked_class_attention(q,k,v,softmax_scaling_layer=self.softmax_scaling_layer).mean(2).transpose(0,1)
  return torch.log(torch.clamp(output,min=1e-5)+3e-5)
 ManyClassDecoder.forward=forward
 try:yield
 finally:ManyClassDecoder.forward=original

def score_values(context,query,known,positives,members):
 labels=np.zeros(len(context),dtype=int);labels[known]=1;model=make('tabpfn3',members,20261107);model.fit(context,labels)
 assert model.executor_.ensemble_preprocessor.subsample_row_indices is None
 out={'native':model.predict_proba(query)[:,1]}
 for name,positive in positives.items():
  with final_values(positive,1-positive,known):out[name]=model.predict_proba(query)[:,1]
 del model;gc.collect();torch.cuda.empty_cache()
 return out
