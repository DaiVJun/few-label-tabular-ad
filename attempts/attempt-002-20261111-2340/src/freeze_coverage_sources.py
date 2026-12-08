"""Freeze the prelisted ten prospective sources after documentation qualification."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.io import arff
from freeze_industrial import encode
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
CFG=json.loads((A/"configs/coverage-confirmation-sources.json").read_text());P=CFG["protocol"];SEED=CFG["seed"]
def prepare(s,j):
    name=s["dataset"];raw=ROOT/"artifacts/data/raw"/name/"uci-20261112";official=None;extras_all={};map_info={}
    if name=="adult":
        tr=pd.read_csv(raw/"adult.data",header=None,skipinitialspace=True,na_values=["?"])
        te=pd.read_csv(raw/"adult.test",header=None,skiprows=1,skipinitialspace=True,na_values=["?"])
        f=pd.concat([tr,te],ignore_index=True);y=(f.iloc[:,-1].astype(str).str.strip().str.rstrip(".")==">50K").to_numpy(int);x=f.iloc[:,:-1]
        assert (len(tr),len(te),x.shape[1])==(32561,16281,14)
        official=(np.arange(len(tr)),np.arange(len(tr),len(f)))
    elif name=="german-credit":
        f=pd.read_csv(raw/"german.data",sep=r"\s+",header=None);y=(f.iloc[:,-1]==2).to_numpy(int);x=f.iloc[:,:-1]
    elif name=="bank-marketing":
        f=pd.read_csv(raw/"bank-full.csv",sep=";");y=(f.pop("y")=="yes").to_numpy(int);x=f.drop(columns="duration")
        cut=int(.7*len(x));official=(np.arange(cut),np.arange(cut+64,len(x)))
    elif name=="qsar-biodegradation":
        f=pd.read_csv(raw/"biodeg.csv",sep=";",header=None);y=(f.iloc[:,-1].astype(str).str.strip()=="RB").to_numpy(int);x=f.iloc[:,:-1]
        assert x.shape==(1055,41)
    elif name=="retinopathy":
        r,_=arff.loadarff(raw/"messidor_features.arff");f=pd.DataFrame(r)
        y=f.iloc[:,-1].astype(float).to_numpy(int);x=f.iloc[:,:-1].drop(columns=[f.columns[1],f.columns[18]])
        assert x.shape==(1151,17)
    elif name=="hill-valley":
        tr=pd.read_csv(raw/"Hill_Valley_with_noise_Training.data");te=pd.read_csv(raw/"Hill_Valley_with_noise_Testing.data")
        f=pd.concat([tr,te],ignore_index=True);y=f.pop("class").to_numpy(int);x=f
        assert (len(tr),len(te),x.shape[1])==(606,606,100)
        official=(np.arange(len(tr)),np.arange(len(tr),len(f)))
    elif name=="vowel":
        f=pd.read_csv(raw/"vowel-context.data",sep=r"\s+",header=None)
        typ=f.iloc[:,-1].to_numpy(int);y=(typ>=6).astype(int);x=f.iloc[:,3:-1]
        official=(np.flatnonzero(f.iloc[:,0]==0),np.flatnonzero(f.iloc[:,0]==1))
        assert set(f.iloc[official[0],1]).isdisjoint(set(f.iloc[official[1],1])) and x.shape==(990,10)
        extras_all={"speaker":f.iloc[:,1].to_numpy(int)}
    elif name=="wifi-rooms":
        f=pd.read_csv(raw/"wifi_localization.txt",sep=r"\s+",header=None);typ=f.iloc[:,-1].to_numpy(int);y=(typ>=3).astype(int);x=f.iloc[:,:-1]
        assert x.shape==(2000,7)
    elif name=="gesture-phase":
        frames=[];videos=[]
        for file in ["a1","a2","a3","b1","b3","c1","c3"]:
            f=pd.read_csv(raw/(file+"_va3.csv"));frames.append(f);videos.extend([file]*len(f))
        f=pd.concat(frames,ignore_index=True);typ=f.pop("Phase").astype(str).str.strip().to_numpy();y=np.isin(typ,["S","H"]).astype(int);x=f
        videos=np.asarray(videos);official=(np.flatnonzero(np.char.startswith(videos,"a")),np.flatnonzero(~np.char.startswith(videos,"a")))
        extras_all={"video":videos};assert x.shape[1]==32
    elif name=="plant-margin":
        f=pd.read_csv(raw/"data_Mar_64.txt",header=None);labels=f.iloc[:,0].astype(str).str.strip()
        classes=sorted(labels.unique());assert len(classes)==100 and all((labels==v).sum()==16 for v in classes)
        mapping={v:i+1 for i,v in enumerate(classes)};typ=labels.map(mapping).to_numpy(int);y=(typ>=91).astype(int);x=f.iloc[:,1:]
        assert x.shape==(1600,64);map_info={"lexicographic_class_mapping":mapping}
    else:raise ValueError(name)
    if name not in ["vowel","wifi-rooms","gesture-phase","plant-margin"]:typ=np.where(y==1,1,0)
    labels=np.where(y==1,np.array([f"{name}-type-{v}" for v in typ]),"reference-normal")
    rng=np.random.default_rng(SEED+j*17)
    if official is None:
        order=rng.permutation(len(x));cut=int(.7*len(x));ci,qi=np.sort(order[:cut]),np.sort(order[cut:])
    else:ci,qi=official
    ci=np.sort(rng.choice(ci,min(len(ci),CFG["cap_context_rows"]),replace=False))
    qi=np.sort(rng.choice(qi,min(len(qi),CFG["cap_query_rows"]),replace=False))
    before=len(qi);hashes=pd.util.hash_pandas_object(x.iloc[ci],index=False).to_numpy()
    qi=qi[~np.isin(pd.util.hash_pandas_object(x.iloc[qi],index=False).to_numpy(),hashes)]
    xx,qq,spec=encode(x.iloc[ci],x.iloc[qi]);spec.update(map_info);cy,ty=y[ci],y[qi]
    assert cy.sum()>=20 and 0<ty.sum()<len(ty),(name,cy.sum(),ty.sum())
    assert np.isfinite(xx).all() and np.isfinite(qq).all() and not np.intersect1d(ci,qi).size
    allowed={"vowel":[[6],[10],[6,7,8],list(range(6,11))],"wifi-rooms":[[3],[4],[3,4]],
        "gesture-phase":[["S"],["H"],["S","H"]],"plant-margin":[list(range(91,96)),list(range(91,101))]}.get(name,[[1],[1]])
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
                "regime":"binary" if name not in ["vowel","wifi-rooms","gesture-phase","plant-margin"] else ("single-type" if len(types)==1 else ("all-types" if len(types)==len(np.unique(typ[y==1])) else "partial-types"))})
    extras={}
    for n,v in extras_all.items():extras["context_"+n]=v[ci];extras["query_"+n]=v[qi]
    return xx,qq,cy,ty,labels[ci],labels[qi],ci,qi,spec,cases,regimes,extras,before-len(qi)
def main():
    dest=ROOT/"benchmarks"/P;assert not dest.exists()
    prepared=[(s,prepare(s,j)) for j,s in enumerate(CFG["sources"])]
    manifest={"schema_version":1,"protocol":P,"datasets":{}};cases=[];regimes=[];evidence=[]
    for s,(x,q,cy,ty,ct,qt,ci,qi,spec,cc,rr,extras,dropped) in prepared:
        name=s["dataset"];path=ROOT/"artifacts/data/frozen"/P/name;assert not path.exists();path.mkdir(parents=True)
        np.savez_compressed(path/"features.npz",context=x,query=q)
        np.savez_compressed(path/"evaluation_only.npz",train_y=cy,test_y=ty,train_type=ct,test_type=qt,
            context_raw_rows=ci,query_raw_rows=qi,**extras)
        (path/"support").mkdir();(path/"support/preprocessing.json").write_text(json.dumps(spec,indent=2)+"\n")
        entry={"features":str((path/"features.npz").relative_to(ROOT)),"evaluation":str((path/"evaluation_only.npz").relative_to(ROOT)),
            "context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],
            "origin":f"artifacts/data/raw/{name}/uci-20261112/source.zip"}
        manifest["datasets"][name]=entry;cases+=cc;regimes+=rr
        evidence.append({"dataset":name,**entry,**s,"context_positives":int(cy.sum()),"query_positives":int(ty.sum()),
            "excluded_query_feature_duplicates":dropped,"cases":len(cc),"given_a":20,"confirmed_normals":0,
            "query_labels_used_for_split_or_preprocessing":False,
            "scope":"fixed descriptive-feature classification proxies; original accuracy/causal claims not reproduced"})
    dest.mkdir()
    for name,d in [("manifest.json",manifest),("cases.json",cases)]: (dest/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
    p=ROOT/"benchmarks/registry.json";r=json.loads(p.read_text());assert P not in [g["id"] for g in r["protocols"]]
    r["protocols"].append({"id":P,"manifest":f"benchmarks/{P}/manifest.json","datasets":len(prepared),"cases":len(cases)})
    r["physical_frozen_tables"]+=len(prepared)
    for s in CFG["sources"]:
        raw=ROOT/"artifacts/data/raw"/s["dataset"];files=[f for f in raw.rglob("*") if f.is_file()]
        r["collections"]["raw"].append({"id":s["dataset"],"path":str(raw.relative_to(ROOT)),"files":len(files),"bytes":sum(f.stat().st_size for f in files)})
    p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
    for name,d in [("coverage-confirmation-data.json",evidence),("coverage-confirmation-case-regimes.json",regimes)]:
        (A/"evidence"/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
    print("FROZEN",P,len(prepared),len(cases))
    for s in evidence:print(s["dataset"],s["context_rows"],s["query_rows"],s["columns"],s["context_positives"],s["query_positives"])
if __name__=="__main__":main()
