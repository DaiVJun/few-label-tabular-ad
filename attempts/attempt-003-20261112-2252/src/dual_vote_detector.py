from project_paths import RUNS
"""Dual evidence final-vote detector. Frozen primary definition in configs/selected-dual-vote.json."""
import gc
import numpy as np
import torch
from teacher_support import profiles,teacher_scores
from src.baselines.run import predict
from pfn_mixed_values import classifier,final_values
from vote_selection import conditional_scores,vote_masks,readout_values

class DualEvidenceDetector:
 def __init__(self,backbone_seed=20261107,teacher_fold_seed=20261108):
  self.backbone_seed=backbone_seed;self.teacher_fold_seed=teacher_fold_seed

 @torch.inference_mode()
 def detect(self,context,known_a,query):
  context=np.asarray(context);query=np.asarray(query);known=np.asarray(known_a,dtype=int)
  assert known.shape==(20,) and len(np.unique(known))==20 and known.min()>=0 and known.max()<len(context) and len(context)>20
  assert context.ndim==query.ndim==2 and context.shape[1]==query.shape[1]
  probability=conditional_scores(context,known,self.backbone_seed,self.teacher_fold_seed)
  outlier,fold=teacher_scores(context,seed=self.teacher_fold_seed)
  selected,unknown=vote_masks(context,known,probability,outlier,fold,self.teacher_fold_seed)
  positive,negative=readout_values(selected,unknown,promotion=1.)
  labels=np.zeros(len(context),dtype=int);labels[known]=1
  model=classifier(self.backbone_seed);model.fit(context,labels)
  assert model.executor_.ensemble_preprocessor.subsample_row_indices is None
  with final_values(positive,negative,known):refined=model.predict_proba(query)[:,1]
  del model;gc.collect();torch.cuda.empty_cache()
  profile={**profiles()["methods"]["tabicl"],"seed":self.backbone_seed}
  native=predict(context,query,[{"id":"same-given20a","known_a":known.tolist()}],profile,"cuda")[0]
  return .5*native.astype(float)+.5*refined.astype(float)
