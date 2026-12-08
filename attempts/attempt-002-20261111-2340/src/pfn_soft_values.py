# Uses TabPFN 8.1.0 source/model interfaces. Built with PriorLabs-TabPFN.
# Original license: attempts/attempt-002-20261111-2340/sources/software/tabpfn-8.1.0-LICENSE.txt (Prior Labs License v1.2).
# Local changes are documented in this module and the attempt README; original weights are unchanged.
"""Continuous U readout values; adapts own pfn_vote final-decoder intervention, no upstream change."""
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from tabpfn import TabPFNClassifier
from tabpfn.architectures.tabpfn_v3 import ManyClassDecoder,_chunked_class_attention
from dual_score import ROOT,profiles

@contextmanager
def soft_values(probability,known,diagnostics=None):
 original=ManyClassDecoder.forward
 known=np.asarray(known);probability=np.asarray(probability,dtype=np.float64)
 assert len(known)==20 and np.isfinite(probability).all() and (probability>=0).all() and (probability<=1).all() and (probability[known]==0).all()
 def forward(self,train_embeddings,test_embeddings,targets):
  output=original(self,train_embeddings,test_embeddings,targets)
  if test_embeddings.shape[1]==0:return output
  b,n,e=train_embeddings.shape;assert n==len(probability)
  a=torch.zeros(n,dtype=torch.bool,device=targets.device);a[known]=True
  positive=targets[:,known[0]].long()
  assert torch.all((targets.long()==positive[:,None])==a[None,:]) and torch.all((targets==0)|(targets==1))
  q=self.q_projection(test_embeddings);k=self.k_projection(train_embeddings.to(q.dtype))
  q=q.view(b,-1,self.num_heads,self.head_dim).contiguous();k=k.view(b,n,self.num_heads,self.head_dim).contiguous()
  weights=torch.as_tensor(probability,device=q.device,dtype=q.dtype)
  v=F.one_hot(targets.long(),num_classes=self.max_num_classes).to(q.dtype)*weights[None,:,None]
  v=v.unsqueeze(2).expand(-1,-1,self.num_heads,-1).contiguous()
  moved=_chunked_class_attention(q,k,v,softmax_scaling_layer=self.softmax_scaling_layer).mean(2).transpose(0,1)
  mass=output.exp()-3e-5;result=output.clone()
  for j in range(b):
   pos=int(positive[j]);neg=1-pos;amount=moved[:,j,neg]
   result[:,j,neg]=torch.log(torch.clamp(mass[:,j,neg]-amount,min=1e-5)+3e-5)
   result[:,j,pos]=torch.log(torch.clamp(mass[:,j,pos]+amount,min=1e-5)+3e-5)
   if diagnostics is not None:diagnostics.append({"queries":len(amount),"moved_negative_mass_fraction":float((amount/mass[:,j,neg].clamp_min(1e-5)).mean())})
  return result
 ManyClassDecoder.forward=forward
 try:yield
 finally:ManyClassDecoder.forward=original

@torch.inference_mode()
def score_values(context,query,known,conditions,seed=20261107):
 p=profiles()["methods"]["tabpfn3"];labels=np.zeros(len(context),dtype=int);labels[known]=1
 model=TabPFNClassifier(model_path=str(ROOT/"artifacts/models"/p["checkpoint"]),n_estimators=4,random_state=seed,
  device="cuda",fit_mode="fit_with_cache",n_jobs=4,inference_precision=torch.float32)
 model.fit(context,labels);assert model.executor_.ensemble_preprocessor.subsample_row_indices is None
 out={"native":model.predict_proba(query)[:,1]};diag={}
 for name,values in conditions.items():
  rows=[]
  with soft_values(values,known,rows):out[name]=model.predict_proba(query)[:,1]
  diag[name]=rows
 return out,diag
