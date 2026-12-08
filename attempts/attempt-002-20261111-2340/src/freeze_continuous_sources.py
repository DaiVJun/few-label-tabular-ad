"""Freeze qualified new sources before any method predictions; source reading and processing scoped in evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.io import arff
from freeze_industrial import encode
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
CFG=json.loads((A/"configs/continuous-confirmation-sources.json").read_text());P=CFG["protocol"];SEED=CFG["seed"]
def prepare(s,j):
 name=s["dataset"];raw=ROOT/"artifacts/data/raw"/name/"uci-20261112";official=None;extras={};info={};allowed=None
 rng=np.random.default_rng(SEED+j*17)
 if name=="mushroom":
  f=pd.read_csv(raw/"agaricus-lepiota.data",header=None,na_values=["?"]);y=f.pop(0).eq("p").to_numpy(int);x=f;assert x.shape==(8124,22)
  info["scope"]="hypothetical species descriptions, poisonous includes unknown edibility; speciesID unavailable; row-level classification proxy"
 elif name=="insurance-coil":
  tr=pd.read_csv(raw/"ticdata2000.txt",sep=r"\s+",header=None);te=pd.read_csv(raw/"ticeval2000.txt",sep=r"\s+",header=None);yy=pd.read_csv(raw/"tictgts2000.txt",header=None).iloc[:,0]
  y=np.r_[tr.iloc[:,-1].to_numpy(int),yy.to_numpy(int)];x=pd.concat([tr.iloc[:,:-1],te],ignore_index=True)
  for n in [0,4]:x[n]=x[n].astype(str)
  official=(np.arange(len(tr)),np.arange(len(tr),len(x)));assert (len(tr),len(te),x.shape[1])==(5822,4000,85)
  info["scope"]="official customer split; zipcode aggregate demographics may recur across customers, no claim of unseen zipcode generalization; CARAVAN removed"
 elif name=="nomao":
  f=pd.read_csv(raw/"Nomao/Nomao.data",header=None,na_values=["?"]);ids=f.pop(0).astype(str);y=f.pop(119).eq(-1).to_numpy(int);x=f
  pairs=[v.split("#") for v in ids];assert all(len(v)==2 for v in pairs)
  parent={}
  def root(v):
   parent.setdefault(v,v)
   while parent[v]!=v:parent[v]=parent[parent[v]];v=parent[v]
   return v
  for left,right in pairs:
   l,r=root(left),root(right)
   if l!=r:parent[r]=l
  group=np.array([root(v[0]) for v in pairs]);unique=np.unique(group);order=rng.permutation(unique);cut=int(.7*len(order))
  official=(np.flatnonzero(np.isin(group,order[:cut])),np.flatnonzero(np.isin(group,order[cut:])))
  assert not set(v for i in official[0] for v in pairs[i])&set(v for i in official[1] for v in pairs[i])
  extras["entity_component"]=group;assert x.shape==(34465,118)
  info["scope"]="nonmatching spot pairs are positive proxy; complete comparison-graph connected components partitioned label-blind; pairID excluded; no same spot across context/query"
  info["components"]=len(unique);info["largest_component_rows"]=int(pd.Series(group).value_counts().max())
 elif name=="polish-bankruptcy":
  records,_=arff.loadarff(raw/"1year.arff");f=pd.DataFrame(records);y=f.pop("class").map(int).to_numpy(int);x=f;assert x.shape==(7027,64)
  info["scope"]="only1year.arff, five-year bankruptcy horizon; other horizons and combined officialCSV unused; no company identifiers available"
 elif name=="taiwan-bankruptcy":
  f=pd.read_csv(raw/"data.csv");y=f.pop("Bankrupt?").to_numpy(int);x=f;assert x.shape==(6819,95)
 elif name=="parkinson-sound":
  f=pd.read_csv(raw/"train_data.txt",header=None);ids=f[0].to_numpy(int);y=f[28].to_numpy(int);x=f.iloc[:,1:27].copy();voice=f.groupby(0,sort=False).cumcount().to_numpy()
  assert x.shape==(1040,26) and (f.groupby(0).size()==26).all() and f.groupby(0)[28].nunique().max()==1
  group=np.unique(ids);order=rng.permutation(group);cut=int(.7*len(order));official=(np.flatnonzero(np.isin(ids,order[:cut])),np.flatnonzero(np.isin(ids,order[cut:])))
  typ=np.select([voice<3,voice<13,voice<17],["vowels","numbers","sentences"],default="words")
  extras["subject"]=ids;extras["voice_order"]=voice
  allowed=[["vowels"],["numbers"],["sentences"],["words"],["vowels","numbers"],["vowels","numbers","sentences","words"]]
  info["scope"]="40subjects,26voices each; subjects disjoint70/30; exclude subjectID and UPDRS; external test has onlyPD so not used for mixed AP; subtypes are recording-strata, not disease subtypes"
 elif name=="thoracic-surgery":
  f=pd.read_csv(raw/"official-data.csv");y=f.pop("Risk1Yr").astype(str).str.upper().eq("T").to_numpy(int);x=f;assert x.shape==(470,16)
  info["scope"]="one-year postoperative death proxy, individual patients; original metadata N/F and summary-statistic typos not reused"
 elif name=="cervical-risk":
  f=pd.read_csv(raw/"risk_factors_cervical_cancer.csv",na_values=["?"]);y=f.pop("Biopsy").to_numpy(int)
  dropped=["Hinselmann","Schiller","Citology","Dx:Cancer","Dx:CIN","Dx:HPV","Dx"];x=f.drop(columns=dropped);assert x.shape==(858,28)
  info["dropped_features"]=dropped;info["scope"]="biopsy positive proxy; other screening endpoints and diagnosis-derived fields excluded before any scoring"
 elif name=="blood-transfusion":
  f=pd.read_csv(raw/"official-data.csv");y=f.pop("Donated_Blood").to_numpy(int);x=f;assert x.shape==(748,4)
  info["scope"]="future March2007 donation minority classification proxy, not naturally pathological anomaly"
 elif name=="wall-following":
  f=pd.read_csv(raw/"sensor_readings_24.data",header=None);typ=f.iloc[:,-1].astype(str).to_numpy();y=(typ!="Move-Forward").astype(int);x=f.iloc[:,:-1];assert x.shape==(5456,24)
  cut=int(.7*len(x));official=(np.arange(cut),np.arange(cut+128,len(x)));extras["time_index"]=np.arange(len(x))
  allowed=[["Slight-Right-Turn"],["Sharp-Right-Turn"],["Slight-Left-Turn"],["Slight-Right-Turn","Sharp-Right-Turn"],["Slight-Right-Turn","Sharp-Right-Turn","Slight-Left-Turn"]]
  info["scope"]="only24-sensor file, not2/4derived representations; first70percent chronological,128sample purge at9Hz; turn action classes are anomaly proxies"
 else:raise ValueError(name)
 if name not in ["parkinson-sound","wall-following"]:typ=np.where(y==1,1,0)
 labels=np.where(y==1,np.array([f"{name}-type-{v}" for v in typ]),"reference-normal")
 if official is None:
  order=rng.permutation(len(x));cut=int(.7*len(x));ci,qi=order[:cut],order[cut:]
 else:ci,qi=official
 ci=rng.choice(ci,min(len(ci),CFG["cap_context_rows"]),replace=False);qi=rng.choice(qi,min(len(qi),CFG["cap_query_rows"]),replace=False)
 before=len(qi);hashes=pd.util.hash_pandas_object(x.iloc[ci],index=False).to_numpy();qi=qi[~np.isin(pd.util.hash_pandas_object(x.iloc[qi],index=False).to_numpy(),hashes)]
 ci=ci[rng.permutation(len(ci))];qi=qi[rng.permutation(len(qi))]
 xx,qq,spec=encode(x.iloc[ci],x.iloc[qi]);spec.update(info);cy,ty=y[ci],y[qi]
 assert cy.sum()>=20 and 0<ty.sum()<len(ty),(name,int(cy.sum()),int(ty.sum()))
 assert np.isfinite(xx).all() and np.isfinite(qq).all() and not np.intersect1d(ci,qi).size
 if "subject" in extras:assert not np.intersect1d(extras["subject"][ci],extras["subject"][qi]).size
 if "entity_component" in extras:assert not np.intersect1d(extras["entity_component"][ci],extras["entity_component"][qi]).size
 alltypes=list(dict.fromkeys(typ[ci][cy==1].tolist()))
 if allowed is None:allowed=[[1],[1]]
 cases=[];regimes=[]
 for g,types in enumerate(allowed):
  candidates=np.flatnonzero((cy==1)&np.isin(typ[ci],types));assert len(candidates)>=20,(name,types,len(candidates))
  for k in range(3):
   arng=np.random.default_rng(SEED+j*1000+g*100+k+4200)
   required=[int(arng.choice(np.flatnonzero((cy==1)&(typ[ci]==t)))) for t in types]
   rest=arng.choice(np.setdiff1d(candidates,required),20-len(required),replace=False)
   known=np.sort(np.r_[required,rest]).tolist();ident=f"{name}-a{len(cases)+1:02d}"
   cases.append({"id":ident,"dataset":name,"known_a":known})
   regimes.append({"dataset":name,"case":ident,"covered_source_types":types,"regime":"binary" if len(alltypes)==1 else ("single-type" if len(types)==1 else ("all-context-types" if set(types)==set(alltypes) else "partial-types"))})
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
   "given_a":20,"confirmed_normals":0,"query_labels_used_for_split_or_preprocessing":False,"scope":"fixed classification, clinical outcome, and action proxies; source documents read, original scientific results not reproduced"})
 dest.mkdir()
 for n,d in [("manifest.json",manifest),("cases.json",cases)]:(dest/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
 p=ROOT/"benchmarks/registry.json";r=json.loads(p.read_text());assert P not in [g["id"] for g in r["protocols"]]
 r["protocols"].append({"id":P,"manifest":f"benchmarks/{P}/manifest.json","datasets":len(prepared),"cases":len(cases)});r["physical_frozen_tables"]+=len(prepared)
 for s in CFG["sources"]:
  raw=ROOT/"artifacts/data/raw"/s["dataset"];files=[f for f in raw.rglob("*") if f.is_file()]
  r["collections"]["raw"].append({"id":s["dataset"],"path":str(raw.relative_to(ROOT)),"files":len(files),"bytes":sum(f.stat().st_size for f in files)})
 p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
 for n,d in [("continuous-confirmation-data.json",evidence),("continuous-confirmation-case-regimes.json",regimes)]:(A/"evidence"/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
 print("FROZEN",P,len(prepared),len(cases))
 for s in evidence:print(s["dataset"],s["context_rows"],s["query_rows"],s["columns"],s["context_positives"],s["query_positives"],s["cases"])
if __name__=="__main__":main()
