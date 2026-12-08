"""Frozen same20A reference-selective final voting; standalone features/A/query interface."""
import numpy as np
import torch
from teacher_support import profiles,teacher_scores,masks
from positive_reference import crossfit_reference,vote_conditions
from pfn_mixed_values import score_mixed
from src.baselines.run import predict

def prepare(context,known_a):
 known_a=np.asarray(known_a,dtype=int)
 assert known_a.shape==(20,) and len(np.unique(known_a))==20
 assert context.ndim==2 and np.isfinite(context).all() and known_a.min()>=0 and known_a.max()<len(context)
 raw,weight,hard,c=crossfit_reference(context,known_a)
 outlier,fold=teacher_scores(context);o=masks(known_a,outlier,fold)['selected']
 values=vote_conditions(raw,weight,hard,o,known_a)['reference-selective']
 return values,{'raw':raw,'weight':weight,'c':c,'outlier':outlier,'outlier_fold':fold,'outlier_mask':o}

def score(context,known_a,query):
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert query.ndim==2 and query.shape[1]==context.shape[1] and np.isfinite(query).all()
 known_a=np.asarray(known_a,dtype=int);values,details=prepare(context,known_a)
 tc=predict(context,query,[{'id':'given20A','known_a':known_a.tolist()}],profiles()['methods']['tabicl'],'cuda')[0]
 pfn=score_mixed(context,query,known_a,{'selected':values})['selected']
 return .5*tc.astype(float)+.5*pfn.astype(float),details
