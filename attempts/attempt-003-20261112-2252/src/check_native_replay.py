"""Bounded diagnosis of new-panel native PFN numeric mismatch; no evaluation truth access."""
import json,sys,gc
import numpy as np
import torch
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases,profiles,teacher_scores
from src.baselines.run import predict,load_scores
from pfn_mixed_values import classifier
from vote_selection import conditional_scores
p='standard-ad-20a-s1-v1';n=sys.argv[1];x,q=load_features(p,n);case=load_cases(p,n)[0];known=np.array(case['known_a']);y=np.zeros(len(x),dtype=int);y[known]=1
ref=load_scores(p,n,'tabpfn3')[0];values={};flags=[]
def state(name):
 flags.append({'at':name,'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,'precision':torch.get_float32_matmul_precision()})
def fit(name):
 state('before-'+name);m=classifier();m.fit(x,y);values[name]=m.predict_proba(q)[:,1];values[name+'-repeat']=m.predict_proba(q)[:,1];del m;gc.collect();torch.cuda.empty_cache();state('after-'+name)
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
fit('fresh-private');values['fresh-public']=predict(x,q,[case],profiles()['methods']['tabpfn3'],'cuda')[0]
state('before-teachers');conditional_scores(x,known);teacher_scores(x);state('after-teachers');fit('after-teachers')
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;fit('reset-fp32')
result={'dataset':n,'flags':flags,'differences_from_public_cache':{k:{'max':float(np.max(np.abs(v-ref))),'mean':float(np.mean(np.abs(v-ref)))} for k,v in values.items()},'fresh_to_after':float(np.max(np.abs(values['fresh-private']-values['after-teachers']))),'fresh_to_reset':float(np.max(np.abs(values['fresh-private']-values['reset-fp32']))),'evaluation_read':False}
(PROJECT/'evidence'/('native-replay-'+n+'.json')).write_text(json.dumps(result,indent=2)+'\n')
out=RUNS/'diagnostics/native-replay'/n;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',reference=ref,**values)
print(json.dumps(result,indent=2))
