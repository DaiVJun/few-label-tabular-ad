# Uses TabPFN 8.1.0 source/model interfaces. Built with PriorLabs-TabPFN.
# Original license: attempts/attempt-002-20261111-2340/sources/software/tabpfn-8.1.0-LICENSE.txt (Prior Labs License v1.2).
# Local changes are documented in this module and the attempt README; original weights are unchanged.
"""Final-decoder negative-vote ablation; preserves the installed model's upstream forward."""
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from tabpfn import TabPFNClassifier
from tabpfn.architectures.tabpfn_v3 import ManyClassDecoder,_chunked_class_attention
from dual_score import ROOT,profiles

@contextmanager
def negative_vote(mask,known,strength,uniform=False,diagnostics=None,promote=False):
 original=ManyClassDecoder.forward
 known=np.asarray(known);mask=np.asarray(mask,dtype=bool)
 assert len(known)==20 and not mask[known].any() and 0<=strength<=1
 def forward(self,train_embeddings,test_embeddings,targets):
  output=original(self,train_embeddings,test_embeddings,targets)
  if test_embeddings.shape[1]==0 or strength==0:return output
  b,n,e=train_embeddings.shape
  assert n==len(mask)
  a=torch.zeros(n,dtype=torch.bool,device=targets.device);a[known]=True
  # The frozen default pipeline does not subsample or reorder rows; class labels can flip.
  positive=targets[:,known[0]].long()
  assert torch.all((targets.long()==positive[:,None])==a[None,:])
  negative=1-positive;assert torch.all((targets==0)|(targets==1))
  mass=output.exp()-3e-5
  if uniform:
   reduction=mass*float(mask.sum()/(n-20))
  else:
   q=self.q_projection(test_embeddings)
   k=self.k_projection(train_embeddings.to(q.dtype))
   q=q.view(b,-1,self.num_heads,self.head_dim).contiguous();k=k.view(b,n,self.num_heads,self.head_dim).contiguous()
   indicator=torch.as_tensor(mask,device=q.device,dtype=q.dtype)
   v=F.one_hot(targets.long(),num_classes=self.max_num_classes).to(q.dtype)*indicator[None,:,None]
   v=v.unsqueeze(2).expand(-1,-1,self.num_heads,-1).contiguous()
   reduction=_chunked_class_attention(q,k,v,softmax_scaling_layer=self.softmax_scaling_layer).mean(2).transpose(0,1)
  result=output.clone()
  for j in range(b):
   neg=int(negative[j]);pos=int(positive[j])
   raw=mass[:,j,neg];removed=reduction[:,j,neg]
   result[:,j,neg]=torch.log(torch.clamp(raw-strength*removed,min=1e-5)+3e-5)
   if promote:result[:,j,pos]=torch.log(torch.clamp(mass[:,j,pos]+strength*removed,min=1e-5)+3e-5)
   else:assert torch.equal(result[:,j,pos],output[:,j,pos])
   if diagnostics is not None:diagnostics.append({"queries":len(raw),"risk_mass_fraction_mean":float((removed/raw.clamp_min(1e-5)).mean()),"known_positive_logits_exact":not promote})
  return result
 ManyClassDecoder.forward=forward
 try:yield
 finally:ManyClassDecoder.forward=original

@torch.inference_mode()
def score_conditions(context,query,known,masks,seed=20261107):
 p=profiles()["methods"]["tabpfn3"];labels=np.zeros(len(context),dtype=int);labels[known]=1
 model=TabPFNClassifier(model_path=str(ROOT/"artifacts/models"/p["checkpoint"]),n_estimators=4,random_state=seed,
  device="cuda",fit_mode="fit_with_cache",n_jobs=4,inference_precision=torch.float32)
 model.fit(context,labels)
 assert model.executor_.ensemble_preprocessor.subsample_row_indices is None
 out={"native":model.predict_proba(query)[:,1]}
 diag={}
 for condition in masks:
  name,mask,strength,uniform=condition[:4];promote=condition[4] if len(condition)>4 else False
  rows=[]
  with negative_vote(mask,known,strength,uniform,rows,promote):out[name]=model.predict_proba(query)[:,1]
  diag[name]=rows
 return out,diag
