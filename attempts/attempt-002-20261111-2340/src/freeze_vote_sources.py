"""Freeze a documented future panel; called before any panel model scoring."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from freeze_industrial import encode
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
CFG=json.loads((A/"configs/vote-confirmation-sources.json").read_text());P=CFG["protocol"];SEED=CFG["seed"]
def prepare(s,j):
 name=s["dataset"];raw=ROOT/"artifacts/data/raw"/name/"uci-20261112";official=None;extras={};info={}
 if name=="credit-default":
  f=pd.read_csv(raw/"official-data.csv");y=f.pop("Y").to_numpy(int);f=f.drop(columns="ID")
  for n in ["X2","X3","X4"]:f[n]=f[n].astype(str)
  x=f;assert x.shape==(30000,23);info["raw_input"]="official-data.csv"
 elif name=="credit-approval":
  f=pd.read_csv(raw/"crx.data",header=None,na_values=["?"]);y=(f.iloc[:,-1].astype(str).str.strip()=="-").to_numpy(int);x=f.iloc[:,:-1]
  assert x.shape==(690,15)
 elif name=="online-shoppers":
  f=pd.read_csv(raw/"online_shoppers_intention.csv");y=f.pop("Revenue").astype(str).str.lower().eq("true").to_numpy(int);x=f.drop(columns="PageValues")
  for n in ["OperatingSystems","Browser","Region","TrafficType","Weekend"]:x[n]=x[n].astype(str)
  info["dropped_feature"]="PageValues: transaction-derived metric, construction provenance not sufficient for a clean predictive interpretation"
 elif name=="indian-liver":
  f=pd.read_csv(raw/"Indian Liver Patient Dataset (ILPD).csv",header=None);y=(f.iloc[:,-1]==1).to_numpy(int);x=f.iloc[:,:-1];assert x.shape==(583,10)
 elif name=="climate-crashes":
  f=pd.read_csv(raw/"pop_failures.dat",sep=r"\s+");y=(f["outcome"]==0).to_numpy(int);groups=f["Study"].to_numpy(int);x=f.drop(columns=["Study","Run","outcome"])
  official=(np.flatnonzero(groups<=2),np.flatnonzero(groups==3));extras["study"]=groups;assert x.shape==(540,18)
 elif name=="spectf-heart":
  tr=pd.read_csv(raw/"SPECTF.train",header=None);te=pd.read_csv(raw/"SPECTF.test",header=None);f=pd.concat([tr,te],ignore_index=True)
  y=f.iloc[:,0].to_numpy(int);x=f.iloc[:,1:];official=(np.arange(len(tr)),np.arange(len(tr),len(f)))
  assert (len(tr),len(te),x.shape[1])==(80,187,44);info["test_version"]="corrected SPECTF.test per 2006 donor note; incorrect file unused"
 elif name=="secom":
  x=pd.read_csv(raw/"secom.data",sep=r"\s+",header=None,na_values=["NaN"])
  f=pd.read_csv(raw/"secom_labels.data",sep=r"\s+",header=None);y=(f.iloc[:,0]==1).to_numpy(int)
  date=pd.to_datetime(f.iloc[:,1],format="%d/%m/%Y %H:%M:%S")
  order=np.argsort(date.to_numpy(),kind="stable");cut=int(.7*len(x));ci=order[:cut]
  qi=order[cut:][date.iloc[order[cut:]].to_numpy()>date.iloc[ci].max()+pd.Timedelta(hours=24)]
  official=(ci,qi);extras["time_ns"]=date.astype("int64").to_numpy();assert len(x)==1567 and x.shape[1]==590
  info["scope"]="590raw sensor columns; metadata says591; labels/time separate. Context70percent chronological; next24hours purged; date excluded from features."
 elif name=="chess-rook-depth":
  f=pd.read_csv(raw/"krkopt.data",header=None);typ=f.iloc[:,-1].astype(str).str.strip().to_numpy();y=np.isin(typ,["zero","one","two","three","four","five","six"]).astype(int);x=f.iloc[:,:-1]
  assert x.shape==(28056,6)
 elif name=="poker-hand":
  tr=pd.read_csv(raw/"poker-hand-training-true.data",header=None);te=pd.read_csv(raw/"poker-hand-testing.data",header=None);f=pd.concat([tr,te],ignore_index=True)
  typ=f.iloc[:,-1].to_numpy(int);y=(typ>0).astype(int);x=f.iloc[:,:-1].copy()
  # Canonical hand identity removes train/query aliases differing only in card order.
  hand=np.sort(x.iloc[:,::2].to_numpy(int)*13+x.iloc[:,1::2].to_numpy(int),axis=1)
  extras["hand"]=pd.util.hash_pandas_object(pd.DataFrame(hand),index=False).to_numpy()
  for n in [0,2,4,6,8]:x[n]=x[n].astype(str)
  official=(np.arange(len(tr)),np.arange(len(tr),len(f)));assert len(tr)==25010 and len(te)==1000000
 elif name=="synthetic-control":
  x=pd.read_csv(raw/"synthetic_control.data",sep=r"\s+",header=None);typ=np.repeat(np.arange(1,7),100);y=(typ>1).astype(int);assert x.shape==(600,60)
 else:raise ValueError(name)
 if name not in ["chess-rook-depth","poker-hand","synthetic-control"]:typ=np.where(y==1,1,0)
 labels=np.where(y==1,np.array([f"{name}-type-{v}" for v in typ]),"reference-normal")
 rng=np.random.default_rng(SEED+j*17)
 if official is None:
  order=rng.permutation(len(x));cut=int(.7*len(x));ci,qi=order[:cut],order[cut:]
 else:ci,qi=official
 ci=rng.choice(ci,min(len(ci),CFG["cap_context_rows"]),replace=False);qi=rng.choice(qi,min(len(qi),CFG["cap_query_rows"]),replace=False)
 before=len(qi);hashes=pd.util.hash_pandas_object(x.iloc[ci],index=False).to_numpy()
 qi=qi[~np.isin(pd.util.hash_pandas_object(x.iloc[qi],index=False).to_numpy(),hashes)]
 if name=="poker-hand":qi=qi[~np.isin(extras["hand"][qi],extras["hand"][ci])]
 ci=ci[rng.permutation(len(ci))];qi=qi[rng.permutation(len(qi))]
 xx,qq,spec=encode(x.iloc[ci],x.iloc[qi]);spec.update(info);cy,ty=y[ci],y[qi]
 assert cy.sum()>=20 and 0<ty.sum()<len(ty),(name,int(cy.sum()),int(ty.sum()))
 assert np.isfinite(xx).all() and np.isfinite(qq).all() and not np.intersect1d(ci,qi).size
 alltypes=list(dict.fromkeys(typ[ci][cy==1].tolist()))
 if name=="chess-rook-depth":allowed=[["five"],["six"],["four","five","six"],alltypes]
 elif name=="poker-hand":allowed=[[1],[2],[3],[1,2,3],alltypes]
 elif name=="synthetic-control":allowed=[[2],[3],[4],[5],[6],[2,3,4],alltypes]
 else:allowed=[[1],[1]]
 cases=[];regimes=[]
 for g,types in enumerate(allowed):
  candidates=np.flatnonzero((cy==1)&np.isin(typ[ci],types));assert len(candidates)>=20,(name,types,len(candidates))
  for k in range(3):
   arng=np.random.default_rng(SEED+j*1000+g*100+k+4200)
   required=[int(arng.choice(np.flatnonzero((cy==1)&(typ[ci]==t)))) for t in types]
   rest=arng.choice(np.setdiff1d(candidates,required),20-len(required),replace=False)
   known=np.sort(np.r_[required,rest]).tolist();ident=f"{name}-a{len(cases)+1:02d}"
   cases.append({"id":ident,"dataset":name,"known_a":known})
   regimes.append({"dataset":name,"case":ident,"covered_source_types":types,
    "regime":"binary" if len(alltypes)==1 else ("single-type" if len(types)==1 else ("all-context-types" if set(types)==set(alltypes) else "partial-types"))})
 result={}
 for n,v in extras.items():result["context_"+n]=v[ci];result["query_"+n]=v[qi]
 return xx,qq,cy,ty,labels[ci],labels[qi],ci,qi,spec,cases,regimes,result,before-len(qi)
def main():
 dest=ROOT/"benchmarks"/P;assert not dest.exists()
 prepared=[(s,prepare(s,j)) for j,s in enumerate(CFG["sources"])]
 manifest={"schema_version":1,"protocol":P,"datasets":{}};cases=[];regimes=[];evidence=[]
 for s,(x,q,cy,ty,ct,qt,ci,qi,spec,cc,rr,extras,dropped) in prepared:
  name=s["dataset"];path=ROOT/"artifacts/data/frozen"/P/name;assert not path.exists();path.mkdir(parents=True)
  np.savez_compressed(path/"features.npz",context=x,query=q)
  np.savez_compressed(path/"evaluation_only.npz",train_y=cy,test_y=ty,train_type=ct,test_type=qt,context_raw_rows=ci,query_raw_rows=qi,**extras)
  (path/"support").mkdir();(path/"support/preprocessing.json").write_text(json.dumps(spec,indent=2)+"\n")
  entry={"features":str((path/"features.npz").relative_to(ROOT)),"evaluation":str((path/"evaluation_only.npz").relative_to(ROOT)),
   "context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],"origin":f"artifacts/data/raw/{name}/uci-20261112/source.zip"}
  manifest["datasets"][name]=entry;cases+=cc;regimes+=rr
  evidence.append({"dataset":name,**entry,**s,"context_positives":int(cy.sum()),"query_positives":int(ty.sum()),"excluded_query_feature_or_hand_duplicates":dropped,"cases":len(cc),
   "given_a":20,"confirmed_normals":0,"query_labels_used_for_split_or_preprocessing":False,"scope":"fixed classification or synthetic-control proxies; source documents read, original scientific results not reproduced"})
 dest.mkdir()
 for n,d in [("manifest.json",manifest),("cases.json",cases)]:(dest/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
 p=ROOT/"benchmarks/registry.json";r=json.loads(p.read_text());assert P not in [g["id"] for g in r["protocols"]]
 r["protocols"].append({"id":P,"manifest":f"benchmarks/{P}/manifest.json","datasets":len(prepared),"cases":len(cases)});r["physical_frozen_tables"]+=len(prepared)
 for s in CFG["sources"]:
  raw=ROOT/"artifacts/data/raw"/s["dataset"];files=[f for f in raw.rglob("*") if f.is_file()]
  r["collections"]["raw"].append({"id":s["dataset"],"path":str(raw.relative_to(ROOT)),"files":len(files),"bytes":sum(f.stat().st_size for f in files)})
 p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
 for n,d in [("vote-confirmation-data.json",evidence),("vote-confirmation-case-regimes.json",regimes)]:(A/"evidence"/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
 print("FROZEN",P,len(prepared),len(cases))
 for s in evidence:print(s["dataset"],s["context_rows"],s["query_rows"],s["columns"],s["context_positives"],s["query_positives"],s["cases"])
if __name__=="__main__":main()
