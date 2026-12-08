"""Final frozen reference-vote API; no dataset identity or private predictions are inputs."""
import json
import numpy as np
import torch
from project_paths import PROJECT
from teacher_support import profiles,teacher_scores,masks
from positive_reference import crossfit_reference
from conservative_values import conditions
from pfn_mixed_values import score_mixed
from src.baselines.run import predict

def score(context,known_a,query):
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 known_a=np.asarray(known_a,dtype=int)
 assert known_a.shape==(20,) and len(np.unique(known_a))==20 and known_a.min()>=0 and known_a.max()<len(context)
 assert context.ndim==query.ndim==2 and context.shape[1]==query.shape[1] and np.isfinite(context).all() and np.isfinite(query).all()
 recipe=json.loads((PROJECT/'configs/final-selected-reference.json').read_text());mode=recipe['vote_mode'];assert mode in ['no-outlier','conditional-outlier']
 raw,weight,_,c=crossfit_reference(context,known_a);outlier=np.zeros(len(context),dtype=bool)
 if mode=='conditional-outlier':
  risk,fold=teacher_scores(context);outlier=masks(known_a,risk,fold)['selected']
 value=conditions(weight,outlier,known_a)[mode]
 tc=predict(context,query,[{'id':'given20A','known_a':known_a.tolist()}],profiles()['methods']['tabicl'],'cuda')[0]
 pfn=score_mixed(context,query,known_a,{mode:value})[mode]
 return .5*tc.astype(float)+.5*pfn.astype(float),{'mode':mode,'raw':raw,'weight':weight,'c':c,'outlier_mask':outlier}
