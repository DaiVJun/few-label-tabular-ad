"""Compare the one differing execution setting against the frozen public PFN path."""
import sys,json,gc
import numpy as np
import torch
from project_paths import ROOT,PROJECT
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases
from src.baselines.run import load_scores
from pfn_mixed_values import classifier,score_mixed
n=sys.argv[1];p='standard-ad-20a-s1-v1'
x,q=load_features(p,n);a=np.array(load_cases(p,n)[0]['known_a']);y=np.zeros(len(x),dtype=int);y[a]=1
ref=load_scores(p,n,'tabpfn3')[0]
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
rows=[]
for mode in [False,True,False,True]:
 with torch.inference_mode(mode):
  m=classifier();m.fit(x,y);s=m.predict_proba(q)[:,1]
 rows.append({'inference_mode_during_fit':mode,'max_difference':float(np.max(np.abs(s-ref)))})
 del m;gc.collect();torch.cuda.empty_cache()
r={'dataset':n,'comparisons':rows,'evaluation_read':False}
(PROJECT/'evidence'/('inference-mode-'+n+'.json')).write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2),flush=True)
