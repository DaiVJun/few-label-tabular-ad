import json
import numpy as np
from scipy.stats import spearmanr
from project_paths import PROJECT,RUNS
from support import load_cases
from fusions import percentile
cfg=json.loads((PROJECT/'configs/panel.json').read_text());recipe=json.loads((PROJECT/'configs/diagnostics.json').read_text())
for task in cfg['tasks']:
 p,n=task['protocol'],task['dataset'];src=RUNS/'core'/p/n;case=load_cases(p,n)[0];receipt=json.loads((src/'receipt.json').read_text());assert receipt['task']==task and receipt['case']==case
 with np.load(src/'scores.npz',allow_pickle=False) as f:s={k:f[k] for k in f.files}
 out=RUNS/'diagnostics'/p/n;v={};records=[]
 for teacher in ['tc2','pfn2','pfn4']:
  for m in [4,8]:
   prefix=teacher+'-r'+str(m)+'-';native=s['native-pfn'+str(m)];readout=s[prefix+'only'];tc=s['native-tc8'];rp,rr,rt=[percentile(x) for x in [native,readout,tc]];d=rr-rp;h=rt-rr;den=float(d@d);b=float(h@d/den) if den>1e-15 else 0.
   v[prefix+'tc-parallel']=rr+.5*b*d;v[prefix+'tc-orthogonal']=rr+.5*(h-b*d)
   assert np.max(np.abs((v[prefix+'tc-parallel']-rr)+(v[prefix+'tc-orthogonal']-rr)+rr-s[prefix+'tc8-rank']))<1e-12
   same_fused=s[prefix+'pfn'+str(m)];half=s[prefix+'half-V']
   records.append({'teacher':teacher,'members':m,'mean_readout_minus_native':float((readout-native).mean()),'native_readout_spearman':float(spearmanr(native,readout).statistic),'TC_readout_spearman':float(spearmanr(tc,readout).statistic),'rank_projection_b':b,'samefit_fusion_vs_halfV_max':float(np.max(np.abs(same_fused-half))),'samefit_fusion_vs_halfV_mean':float(np.mean(np.abs(same_fused-half)))})
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v);(out/'receipt.json').write_text(json.dumps({'task':task,'case':case,'config':recipe,'evaluation_read':False,'records':records},indent=2)+'\n',encoding='utf-8')
print('DIAGNOSTICS_SEALED',len(cfg['tasks']),flush=True)
