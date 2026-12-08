"""Fixed20A detector: abstain riskU negative votes in frozenPFN3, then average nativeTC8."""
import gc
import numpy as np
import torch
from tabpfn import TabPFNClassifier
from dual_score import ROOT,profiles,teacher_scores,masks
from src.baselines.run import predict
from pfn_vote import negative_vote
class VoteAbstentionDetector:
 def __init__(self,backbone_seed=20261107,teacher_fold_seed=20261108):
  self.backbone_seed=backbone_seed;self.teacher_fold_seed=teacher_fold_seed
 @torch.inference_mode()
 def detect(self,context,known_a,query):
  known=np.asarray(known_a);assert len(known)==len(np.unique(known))==20
  t,fold=teacher_scores(context,seed=self.teacher_fold_seed);risk=masks(known,t,fold)["selected"]
  ps=profiles()["methods"];p=ps["tabpfn3"];labels=np.zeros(len(context),dtype=int);labels[known]=1
  model=TabPFNClassifier(model_path=str(ROOT/"artifacts/models"/p["checkpoint"]),n_estimators=4,random_state=self.backbone_seed,
   device="cuda",fit_mode="fit_with_cache",n_jobs=4,inference_precision=torch.float32)
  model.fit(context,labels);assert model.executor_.ensemble_preprocessor.subsample_row_indices is None
  with negative_vote(risk,known,1.):refined=model.predict_proba(query)[:,1]
  del model;gc.collect();torch.cuda.empty_cache()
  native=predict(context,query,[{"id":"given20a","known_a":known.tolist()}],{**ps["tabicl"],"seed":self.backbone_seed},"cuda")[0]
  return .5*native.astype(float)+.5*refined.astype(float)
