"""Official feature-conditional density, full rows/features; no anomaly labels."""
import argparse,fcntl,gc,json,random,time
import numpy as np
import torch
from tabpfn import TabPFNRegressor
from project_paths import ROOT,PROJECT,RUNS
from support import load_features
from model_calls import make
from fusions import percentile
from unsup_compat import infer_categorical_features
from vendor_unsupervised import TabPFNUnsupervisedModel,efficient_random_permutation

def encode(x,q):
 x=x.astype(np.float32,copy=True);q=q.astype(np.float32,copy=True);cats=infer_categorical_features(x)
 for j in cats:
  values=np.unique(x[:,j]);idx=np.searchsorted(values,q[:,j]);valid=(idx<len(values)) & (values[np.minimum(idx,len(values)-1)]==q[:,j])
  x[:,j]=np.searchsorted(values,x[:,j]);q[:,j]=np.where(valid,idx,-1)
 return x,q,cats

def run(task,only_permutation=None):
 recipe=json.loads((PROJECT/'configs/zeroa-experiments.json').read_text());out=RUNS/'zeroa'/task['protocol']/task['dataset'];out.mkdir(parents=True,exist_ok=True)
 x,q=load_features(task['protocol'],task['dataset']);x,q,cats=encode(x,q);seed=recipe['seed'];random.seed(seed)
 orders=[list(v) for v in efficient_random_permutation(list(range(x.shape[1])),recipe['n_permutations'])];assert len(orders)==recipe['n_permutations']
 receipt={'task':task,'config':recipe,'evaluation_read':False,'target_labels_used':0,'context_rows':len(x),'query_rows':len(q),'features':x.shape[1],'categorical_columns':cats,'permutations':orders}
 if (out/'receipt.json').exists():
  assert json.loads((out/'receipt.json').read_text())==receipt;return
 todo=[i for i in range(len(orders)) if (only_permutation is None or i==only_permutation) and not (out/f'permutation-{i:02d}.npy').exists()]
 if todo:
  clf=make('tabpfn3',recipe['members_each_conditional_model'],seed)
  reg=TabPFNRegressor(model_path=str(ROOT/recipe['regressor_checkpoint']),n_estimators=recipe['members_each_conditional_model'],random_state=seed,device='cuda',fit_mode='fit_with_cache',n_jobs=4,inference_precision=torch.float32)
  model=TabPFNUnsupervisedModel(clf,reg);model.fit(x);query=torch.tensor(q,dtype=torch.float32)
  density=model.density_;count=[0];start=time.monotonic();constant=np.all(x==x[:1],axis=0);fallbacks=[];current_permutation=[None]
  def progress(X_predict,X_fit,conditional_idx,column_idx):
   effective=conditional_idx
   if conditional_idx and constant[list(conditional_idx)].all():
    effective=[];fallbacks.append({'permutation':current_permutation[0],'target_column':column_idx,'constant_conditioning_columns':list(conditional_idx)})
    print('CONSTANT_PREFIX_MARGINAL',current_permutation[0],column_idx,flush=True)
   z=density(X_predict,X_fit,effective,column_idx);count[0]+=1
   if count[0]%10==0:print('FEATURE_FITS',task['case'],count[0],round(time.monotonic()-start,1),flush=True)
   return z
  model.density_=progress
  for i in todo:
   current_permutation[0]=i;print('PERMUTATION_START',task['case'],i,flush=True);random.seed(seed+i);np.random.seed(seed+i);torch.manual_seed(seed+i)
   z=model.outliers_single_permutation_(query,orders[i]).detach().cpu().numpy();assert z.shape==(len(q),) and not np.isnan(z).any() and not np.isposinf(z).any()
   with (out/f'permutation-{i:02d}.tmp').open('wb') as f:np.save(f,z,allow_pickle=False)
   (out/f'permutation-{i:02d}.tmp').replace(out/f'permutation-{i:02d}.npy')
   detail={'rule':'constant-prefix-to-official-marginal-v1','fallbacks':[z for z in fallbacks if z['permutation']==i]}
   (out/f'permutation-{i:02d}-compatibility.json').write_text(json.dumps(detail,indent=2)+chr(10))
   print('PERMUTATION_DONE',task['case'],i,round(time.monotonic()-start,1),flush=True)
  del model,clf,reg;gc.collect();torch.cuda.empty_cache()
 if not all((out/f'permutation-{i:02d}.npy').exists() for i in range(len(orders))):return
 logs=torch.from_numpy(np.stack([np.load(out/f'permutation-{i:02d}.npy',allow_pickle=False) for i in range(len(orders))]));score=-(torch.logsumexp(logs,dim=0)-np.log(len(orders))).numpy();assert not np.isnan(score).any() and not np.isneginf(score).any()
 np.save(out/'raw-anomaly.npy',score,allow_pickle=False);np.savez_compressed(out/'scores.npz',**{'zeroa-pfn':percentile(score)});(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('ZEROA_SEALED',task['case'],flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);parser.add_argument('--permutation',type=int);args=parser.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 panel=json.loads((PROJECT/'configs/panel.json').read_text());task=next(x for x in panel['tasks'] if x['case']==args.case);lock=RUNS/'zeroa'/task['protocol']/task['dataset']/'run.lock';lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);run(task,args.permutation)
