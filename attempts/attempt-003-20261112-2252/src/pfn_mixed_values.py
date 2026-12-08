from project_paths import RUNS
# Uses TabPFN 8.1.0 source/model interfaces. Built with PriorLabs-TabPFN.
# Original license: attempts/attempt-003-20261112-2252/sources/software/tabpfn-8.1.0-LICENSE.txt (Prior Labs License v1.2).
# Local changes are documented in this module and the project README; original weights are unchanged.
"""Final values [U-negative,U-positive], copied from saved installed ManyClassDecoder forward with only values changed."""
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from tabpfn import TabPFNClassifier
from tabpfn.architectures.tabpfn_v3 import ManyClassDecoder,TrainableOrthogonalEmbedding,_chunked_class_attention
from teacher_support import ROOT,profiles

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

@contextmanager
def upstream_soft_values(probability,known):
 original=TrainableOrthogonalEmbedding.forward
 probability=np.asarray(probability);known=np.asarray(known)
 def forward(self,x):
  output=original(self,x);assert x.ndim==2 and x.shape[1]==len(probability)
  positive=x[:,known[0]].long();a=torch.zeros(x.shape[1],device=x.device,dtype=torch.bool);a[known]=True
  assert torch.all((x.long()==positive[:,None])==a[None,:])
  delta=self.embedding(positive)-self.embedding(1-positive)
  weight=torch.as_tensor(probability,device=output.device,dtype=output.dtype)
  return output+weight[None,:,None]*delta[:,None,:]
 TrainableOrthogonalEmbedding.forward=forward
 try:yield
 finally:TrainableOrthogonalEmbedding.forward=original

@contextmanager
def upstream_mixed_values(positive,negative,known):
 original=TrainableOrthogonalEmbedding.forward
 positive=np.asarray(positive);negative=np.asarray(negative);known=np.asarray(known)
 assert (positive[known]==0).all() and (negative[known]==1).all()
 def forward(self,x):
  output=original(self,x);assert x.ndim==2 and x.shape[1]==len(positive)
  pos=x[:,known[0]].long();a=torch.zeros(x.shape[1],device=x.device,dtype=torch.bool);a[known]=True
  assert torch.all((x.long()==pos[:,None])==a[None,:])
  pp=torch.as_tensor(positive,device=output.device,dtype=output.dtype)
  nn=torch.as_tensor(negative,device=output.device,dtype=output.dtype)
  delta=self.embedding(pos)-self.embedding(1-pos)
  return output*(pp+nn)[None,:,None]+pp[None,:,None]*delta[:,None,:]
 TrainableOrthogonalEmbedding.forward=forward
 try:yield
 finally:TrainableOrthogonalEmbedding.forward=original

def classifier(seed=20261107):
 p=profiles()["methods"]["tabpfn3"]
 return TabPFNClassifier(model_path=str(ROOT/"artifacts/models"/p["checkpoint"]),n_estimators=4,random_state=seed,
  device="cuda",fit_mode="fit_with_cache",n_jobs=4,inference_precision=torch.float32)

def score_mixed(context,query,known,conditions,seed=20261107,location_probability=None,upstream_condition=None):
 labels=np.zeros(len(context),dtype=int);labels[known]=1;model=classifier(seed);model.fit(context,labels)
 assert model.executor_.ensemble_preprocessor.subsample_row_indices is None
 out={"native":model.predict_proba(query)[:,1]}
 for name,(positive,negative) in conditions.items():
  with final_values(positive,negative,known):out[name]=model.predict_proba(query)[:,1]
 del model
 if location_probability is not None:
  with upstream_soft_values(location_probability,known):
   model=classifier(seed);model.fit(context,labels)
   assert model.executor_.ensemble_preprocessor.subsample_row_indices is None
   with final_values(location_probability,1-location_probability,known):out["upstream-and-readout-soft"]=model.predict_proba(query)[:,1]
 if upstream_condition is not None:
  positive,negative=upstream_condition
  with upstream_mixed_values(positive,negative,known):
   model=classifier(seed);model.fit(context,labels)
   assert model.executor_.ensemble_preprocessor.subsample_row_indices is None
   with final_values(positive,negative,known):out["upstream-mixed-values"]=model.predict_proba(query)[:,1]
 return out
