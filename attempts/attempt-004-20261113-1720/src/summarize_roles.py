"""Posthoc paired factorial summary from the fixed role matrix; no model selection."""
import argparse
import numpy as np
import pandas as pd
from project_paths import PROJECT
p=argparse.ArgumentParser();p.add_argument('--include-zeroa',action='store_true');args=p.parse_args()
out=PROJECT/'results'/('complete' if args.include_zeroa else 'core')
w=pd.read_csv(out/'by-source.csv').pivot(index='dataset',columns='method',values='global_ap')
rows=[];summary=[];rng=np.random.default_rng(20261113);boot=rng.integers(len(w),size=(20000,len(w)))
for teacher in ['tc2','pfn2','pfn4']:
 r=w[teacher+'-r4-only'];f=w[teacher+'-r4-tc8'];native=w['native-pfn4'];pair=w['native-pair']
 values={'U_readout_gain':r-native,'TC_fusion_gain_without_U':pair-native,'TC_fusion_gain_after_U':f-r,'interaction':(f-r)-(pair-native)}
 for name,d in values.items():
  rows.extend({'dataset':n,'teacher':teacher,'quantity':name,'delta_ap':float(v)} for n,v in d.items())
  samples=d.to_numpy()[boot].mean(1);summary.append({'teacher':teacher,'quantity':name,'sources':len(w),'mean_delta_ap':d.mean(),'wins':int((d>1e-9).sum()),'bootstrap95_low':np.quantile(samples,.025),'bootstrap95_high':np.quantile(samples,.975)})
pd.DataFrame(rows).to_csv(out/'interaction-by-source.csv',index=False)
pd.DataFrame(summary).to_csv(out/'interaction-summary.csv',index=False)
print(pd.DataFrame(summary).round(6).to_string(index=False))
