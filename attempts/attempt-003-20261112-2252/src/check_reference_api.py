"""Standalone API replay and query-order check with private-run reads blocked during calls."""
import argparse,sys,json,time,os
import numpy as np
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases
parser=argparse.ArgumentParser();parser.add_argument('dataset');parser.add_argument('--seed',type=int,default=1);parser.add_argument('--conservative',action='store_true');args=parser.parse_args()
if args.conservative:
 from conservative_detector import score
 recipe=json.loads((PROJECT/'configs/final-selected-reference.json').read_text());source='conservative-development';method=recipe['selected_method'];prefix='conservative-api-'
else:
 from reference_detector import score
 source='positive-reference';method='reference-selective-plus-tc';prefix='reference-api-'
n=args.dataset;p=f'standard-ad-20a-s{args.seed}-v1';x,q=load_features(p,n);a=np.array(load_cases(p,n)[0]['known_a'])
with np.load(RUNS/source/p/n/'scores.npz',allow_pickle=False) as f:expected=f[method]
with np.load(RUNS/('positive-reference' if args.seed<=3 else 'confirmation')/p/n/'teachers.npz',allow_pickle=False) as f:weight=f['weight']
x0,q0,a0=x.copy(),q.copy(),a.copy();guard=False

def no_private_runs(event,args):
 if guard and event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and 'artifacts/runs/' in os.fsdecode(args[0]):
  raise AssertionError('Standalone method attempted to open private run artifacts')
sys.addaudithook(no_private_runs)
# Source locations must resolve from the module,not the caller cwd.
os.chdir(ROOT.parent)
guard=True;start=time.monotonic();s,d=score(x,a,q);seconds=time.monotonic()-start
permutation=np.random.default_rng(20261113).permutation(len(q));t,_=score(x,a,q[permutation]);guard=False
assert np.array_equal(x,x0) and np.array_equal(q,q0) and np.array_equal(a,a0)
replay=float(np.max(np.abs(s-expected)));order=float(np.max(np.abs(t-s[permutation])));werror=float(np.max(np.abs(d['weight']-weight)))
assert replay<1e-5 and order<1e-5 and werror<1e-5,(replay,order,werror)
r={'protocol':p,'dataset':n,'context_rows':len(x),'query_rows':len(q),'columns':x.shape[1],'max_sealed_score_difference':replay,'max_query_permutation_difference':order,'max_weight_difference':werror,'caller_inputs_unchanged':True,'private_runs_reads_blocked_during_API':True,'evaluation_read':False,'standalone_seconds':seconds,'target_updates':0}
(PROJECT/'evidence'/(prefix+n+('-s'+str(args.seed) if args.conservative else '')+'.json')).write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2),flush=True)
