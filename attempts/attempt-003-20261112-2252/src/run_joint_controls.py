"""Score-only transport controls, separate from hidden-label evaluation."""
import json,sys
import numpy as np
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_cases
from src.baselines.run import load_scores
cfg=json.loads((PROJECT/'configs/standard-panel.json').read_text());recipe=json.loads((PROJECT/'configs/joint-controls.json').read_text())
for task in cfg['tasks']:
 p,n=task['protocol'],task['dataset'];case=load_cases(p,n)[0];source=RUNS/'cross-teacher'/p/n
 r=json.loads((source/'receipt.json').read_text());assert r['task']==task and r['case']==case
 with np.load(source/'teachers.npz',allow_pickle=False) as f:tq=f['tc_query']
 tc,pfn=[load_scores(p,n,m)[0] for m in ['tabicl','tabpfn3']]
 v={'joint-tc-support-ensemble':.25*tc.astype(float)+.25*tq.astype(float)+.5*pfn.astype(float),'joint-tc-pfn-pair':.5*tq.astype(float)+.5*pfn.astype(float)}
 assert all(s.shape==pfn.shape and np.isfinite(s).all() for s in v.values())
 out=RUNS/'joint-controls'/p/n;assert not (out/'receipt.json').exists();out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v)
 (out/'receipt.json').write_text(json.dumps({'task':task,'case':case,'config':recipe,'evaluation_read':False,'new_model_fits':0},indent=2)+'\n')
print('JOINT_CONTROLS_SEALED',len(cfg['tasks']),flush=True)
