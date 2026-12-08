"""Constructor diagnostic wrappers from frozen public classifiers.py;only requested members/seed differ.
A cached model object is needed to score held rows andquery separately without changing held prediction batches.
Source publicconstructor:original-revision-omitted/src/baselines/classifiers.py;not a new publicbaseline.
"""
import torch
from support import ROOT,profiles

def make(kind,members,seed):
 p=profiles()['methods'][kind];path=ROOT/'artifacts/models'/p['checkpoint']
 if kind=='tabicl':
  from tabicl import TabICLClassifier
  return TabICLClassifier(model_path=path,allow_auto_download=False,device='cuda',n_estimators=members,random_state=seed,kv_cache=True,batch_size=2,use_amp=False,use_fa3=False,n_jobs=1)
 from tabpfn import TabPFNClassifier
 return TabPFNClassifier(model_path=str(path),n_estimators=members,random_state=seed,device='cuda',fit_mode='fit_with_cache',n_jobs=4,inference_precision=torch.float32)
