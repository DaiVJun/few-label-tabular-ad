"""Locate native query-subset effects using the identical public native configurations."""
import argparse,json
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,profiles
from src.baselines.run import predict,load_scores
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/vote-confirmation-sources.json").read_text());p=cfg["protocol"]
for item in cfg["sources"][args.shard::2]:
 n=item["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"vote-native-subset"/p/n
 if (out/"receipt.json").exists():continue
 x,q=load_features(p,n);c=load_cases(p,n)[0];take=np.arange(min(32,len(q)));values={};rows={}
 for m in ["tabicl","tabpfn3"]:
  actual=predict(x,q[take],[c],profiles()["methods"][m],"cuda")[0];expected=load_scores(p,n,m)[0,take]
  values[m]=actual;rows[m]=float(np.abs(actual-expected).max())
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",**values)
 (out/"receipt.json").write_text(json.dumps({"dataset":n,"subset_rows":len(take),"max_probability_difference_vs_fullpool":rows,"target_updates":0,"evaluation_read":False},indent=2)+"\n")
 print("NATIVE_QUERY_SUBSET",n,rows,flush=True)
