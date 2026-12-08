"""Seal the frozen vote detector and prespecified controls on the independent ten-source panel."""
import argparse,json,time,gc
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,run_dataset,profiles,teacher_scores,masks,identity
from src.baselines.run import predict
from pfn_vote import score_conditions
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=range(4),required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/vote-confirmation-sources.json").read_text());recipe=json.loads((ATTEMPT/"configs/selected-vote.json").read_text());protocol=cfg["protocol"]
for item in cfg["sources"][args.shard::4]:
 n=item["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"pfn-vote/confirmation"/protocol/n
 if (out/"receipt.json").exists():continue
 out.mkdir(parents=True,exist_ok=True);start=time.monotonic();x,q=load_features(protocol,n);cases=load_cases(protocol,n)
 methods=["tabicl","tabicl-16","tabpfn3","iclad-port-20a","tactic-noisy"];baselines=run_dataset(protocol,n,methods,cache_only=False)
 t,fold=teacher_scores(x,out/"teacher08.npz");t9,f9=teacher_scores(x,out/"teacher09.npz",seed=20261109)
 values={};selected=[];random=[];diagnostics=[];timings=[]
 for ci,c in enumerate(cases):
  a=np.asarray(c["known_a"]);mm=masks(a,t,fold);mm9=masks(a,t9,f9);selected.append(mm["selected"]);random.append(mm["random"])
  controls=[("zero",mm["selected"],0.,False),("risk-half",mm["selected"],.5,False),("risk-zero",mm["selected"],1.,False),
   ("random-zero",mm["random"],1.,False),("uniform-zero",mm["selected"],1.,True),
   ("risk10",masks(a,t,fold,fraction=.1)["selected"],1.,False),("risk30",masks(a,t,fold,fraction=.3)["selected"],1.,False),
   ("teacher-seed09",mm9["selected"],1.,False),("pseudo-positive",mm["selected"],1.,False,True)]
  tick=time.monotonic();v,diag=score_conditions(x,q,a,controls)
  elapsed=time.monotonic()-tick;diagnostics.append({"case":c["id"],"native_cache_max_difference":float(np.abs(v["native"]-baselines["tabpfn3"][ci]).max()),
   "zero_intervention_max_difference":float(np.abs(v["zero"]-v["native"]).max()),"decoder":diag})
  keep=np.flatnonzero(~mm["selected"]);a2=np.searchsorted(keep,a);assert np.array_equal(keep[a2],a)
  tick=time.monotonic();v["row-remove"]=predict(x[keep],q,[{"id":c["id"],"known_a":a2.tolist()}],profiles()["methods"]["tabpfn3"],"cuda")[0];drop_elapsed=time.monotonic()-tick
  tick=time.monotonic();v["pfn12"]=predict(x,q,[c],{**profiles()["methods"]["tabpfn3"],"members":12},"cuda")[0];ens_elapsed=time.monotonic()-tick
  for name in ["risk-half","risk-zero","random-zero","uniform-zero","risk10","risk30","teacher-seed09","pseudo-positive","row-remove"]:
   v[name+"-plus-tc"]=.5*v[name].astype(float)+.5*baselines["tabicl"][ci].astype(float)
  v["primary"]=v["risk-zero-plus-tc"];v["native-pair"]=.5*baselines["tabicl"][ci].astype(float)+.5*baselines["tabpfn3"][ci].astype(float)
  tick=time.monotonic();replay,replay_diag=score_conditions(x,q,a,[("risk-zero",mm["selected"],1.,False)],seed=20261108)
  v["pfn-seed08"]=replay["native"];v["risk-zero-seed08"]=replay["risk-zero"]
  v["tc-seed08"]=predict(x,q,[c],{**profiles()["methods"]["tabicl"],"seed":20261108},"cuda")[0]
  v["native-pair-seed08"]=.5*v["tc-seed08"].astype(float)+.5*v["pfn-seed08"].astype(float)
  v["primary-seed08"]=.5*v["tc-seed08"].astype(float)+.5*v["risk-zero-seed08"].astype(float)
  timings.append({"case":c["id"],"all_vote_controls_seconds":elapsed,"row_remove_seconds":drop_elapsed,"pfn12_seconds":ens_elapsed,"seed08_seconds":time.monotonic()-tick})
  for k,r in v.items():values.setdefault(k,[]).append(r)
  np.savez_compressed(out/"progress.npz",**{k:np.stack(v) for k,v in values.items()},_case_ids=np.asarray([c["id"] for c in cases[:ci+1]]))
  gc.collect();torch.cuda.empty_cache();print("VOTE_CONFIRM_CASE",n,ci+1,len(cases),flush=True)
 np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()});(out/"progress.npz").unlink(missing_ok=True)
 np.savez_compressed(out/"masks.npz",selected=np.stack(selected),random=np.stack(random))
 (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":n,"recipe":recipe,"case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],
  "target_updates":0,"source_parameter_updates":0,"evaluation_read":False,"seconds":time.monotonic()-start,"diagnostics":diagnostics,"timings":timings,
  "baseline_identities":{m:identity(protocol,n,m) for m in methods}},indent=2)+"\n")
 print("VOTE_CONFIRM_SEALED",n,flush=True)
