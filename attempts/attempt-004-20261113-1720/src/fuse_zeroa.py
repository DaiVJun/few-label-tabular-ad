"""Sealed 0A density plus own core readouts; no evaluation truth."""
import json
import numpy as np
from project_paths import PROJECT,RUNS
from support import load_cases
from fusions import percentile,quantile_match
recipe=json.loads((PROJECT/'configs/zeroa-experiments.json').read_text());panel=json.loads((PROJECT/'configs/panel.json').read_text())
for task in panel['tasks']:
 p,n=task['protocol'],task['dataset'];receipt=json.loads((RUNS/'zeroa'/p/n/'receipt.json').read_text());assert receipt['task']==task and receipt['config']==recipe and not receipt['evaluation_read'] and receipt['target_labels_used']==0
 with np.load(RUNS/'zeroa'/p/n/'scores.npz',allow_pickle=False) as f:z=f['zeroa-pfn']
 with np.load(RUNS/'core'/p/n/'scores.npz',allow_pickle=False) as f:core={k:f[k] for k in f.files}
 scores={'zeroa-pfn':z};zr=percentile(z)
 for teacher in ['tc2','pfn2','pfn4']:
  for m in [4,8]:
   prefix=teacher+'-r'+str(m)+'-';r=core[prefix+'only'];scores[prefix+'zeroa-pfn']=.5*r+.5*zr;scores[prefix+'zeroa-pfn-rank']=.5*percentile(r)+.5*zr;scores[prefix+'zeroa-pfn-qmap']=.5*r+.5*quantile_match(z,core['native-pfn'+str(m)])
 out=RUNS/'zeroa-fusions'/p/n;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**scores);(out/'receipt.json').write_text(json.dumps({'task':task,'case':load_cases(p,n)[0],'config':recipe,'evaluation_read':False},indent=2)+'\n')
print('ZEROA_FUSIONS_SEALED',len(panel['tasks']))
