"""Freeze the ten prelisted sources; no score-dependent source or A selection."""
from pathlib import Path
import io,json,subprocess
import numpy as np
import pandas as pd
from scipy.io import arff
from freeze_industrial import encode
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
CFG=json.loads((A/"configs/meta-confirmation-sources.json").read_text());P=CFG["protocol"];SEED=CFG["seed"]
def table(name,file):
    return pd.read_csv(ROOT/"artifacts/data/raw"/name/"uci-20261112"/file,header=None,na_values=["?"])
def compressed(name,file):
    p=ROOT/"artifacts/data/raw"/name/"uci-20261112"/file
    data=subprocess.run(["gzip","-cd",str(p)],check=True,capture_output=True).stdout
    return pd.read_csv(io.BytesIO(data),header=None)
def prepare(s,j):
    name=s["dataset"];groups=None;official=None
    if name=="wdbc":
        f=table(name,"wdbc.data");y=(f.iloc[:,1]=="M").to_numpy(int);x=f.iloc[:,2:]
    elif name=="magic":
        f=table(name,"magic04.data");y=(f.iloc[:,-1]=="h").to_numpy(int);x=f.iloc[:,:-1]
    elif name=="banknote":
        f=table(name,"data_banknote_authentication.txt");y=f.iloc[:,-1].to_numpy(int);x=f.iloc[:,:-1]
    elif name=="eeg-eye-state":
        records,_=arff.loadarff(ROOT/"artifacts/data/raw"/name/"uci-20261112/EEG Eye State.arff")
        f=pd.DataFrame(records);y=f.iloc[:,-1].astype(float).to_numpy(int);x=f.iloc[:,:-1]
    elif name=="mammographic-mass":
        f=table(name,"mammographic_masses.data");y=f.iloc[:,-1].to_numpy(int);x=f.iloc[:,1:-1].copy()
        for k in [2,3]:x[k]=x[k].map(lambda v: "missing" if pd.isna(v) else str(int(v)))
    elif name=="isolet":
        train=compressed(name,"isolet1+2+3+4.data.Z");test=compressed(name,"isolet5.data.Z")
        f=pd.concat([train,test],ignore_index=True);typ=f.iloc[:,-1].to_numpy(float).astype(int)
        y=(typ>=14).astype(int);x=f.iloc[:,:-1];official=(np.arange(len(train)),np.arange(len(train),len(f)))
        assert (len(train),len(test),x.shape[1])==(6238,1559,617)
    elif name=="libras":
        f=table(name,"movement_libras.data");typ=f.iloc[:,-1].to_numpy(int);y=(typ>=11).astype(int);x=f.iloc[:,:-1]
    elif name=="spambase":
        f=table(name,"spambase.data");y=f.iloc[:,-1].to_numpy(int);x=f.iloc[:,:-1]
    elif name=="sonar":
        f=table(name,"sonar.all-data");y=(f.iloc[:,-1]=="M").to_numpy(int);x=f.iloc[:,:-1]
    elif name=="musk-two":
        f=compressed(name,"clean2.data.Z");groups=f.iloc[:,0].astype(str).to_numpy()
        y=f.iloc[:,-1].to_numpy(float).astype(int);x=f.iloc[:,2:-1]
        assert len(np.unique(groups))==102 and x.shape==(6598,166)
    else:raise ValueError(name)
    if name not in ["isolet","libras"]:typ=np.where(y==1,1,0)
    labels=np.where(y==1,np.array([f"{name}-type-{t}" for t in typ]),"reference-normal")
    rng=np.random.default_rng(SEED+j*17)
    if official is not None:ci,qi=official
    elif groups is not None:
        unique=np.unique(groups);order=rng.permutation(unique);cut=int(.7*len(order))
        ci=np.flatnonzero(np.isin(groups,order[:cut]));qi=np.flatnonzero(np.isin(groups,order[cut:]))
        assert set(groups[ci]).isdisjoint(set(groups[qi]))
    elif name=="eeg-eye-state":
        cut=int(.7*len(x));ci,qi=np.arange(cut),np.arange(cut+128,len(x))
    else:
        order=rng.permutation(len(x));cut=int(.7*len(x));ci,qi=np.sort(order[:cut]),np.sort(order[cut:])
    ci=np.sort(rng.choice(ci,min(len(ci),CFG["cap_context_rows"]),replace=False))
    qi=np.sort(rng.choice(qi,min(len(qi),CFG["cap_query_rows"]),replace=False))
    before=len(qi);hashes=pd.util.hash_pandas_object(x.iloc[ci],index=False).to_numpy()
    qi=qi[~np.isin(pd.util.hash_pandas_object(x.iloc[qi],index=False).to_numpy(),hashes)]
    xx,qq,spec=encode(x.iloc[ci],x.iloc[qi]);cy,ty=y[ci],y[qi]
    assert cy.sum()>=20 and 0<ty.sum()<len(ty),(name,int(cy.sum()),int(ty.sum()),len(ty))
    assert np.isfinite(xx).all() and np.isfinite(qq).all() and not np.intersect1d(ci,qi).size
    if name=="isolet":allowed=[[14],[20],[26],list(range(14,20)),list(range(14,27))]
    elif name=="libras":allowed=[list(range(11,14)),list(range(11,16))]
    else:allowed=[[1],[1]]
    cases=[];regimes=[]
    for g,types in enumerate(allowed):
        candidates=np.flatnonzero((cy==1)&np.isin(typ[ci],types))
        assert len(candidates)>=20,(name,types,len(candidates))
        for k in range(3):
            arng=np.random.default_rng(SEED+j*1000+g*100+k+4200)
            required=[int(arng.choice(np.flatnonzero((cy==1)&(typ[ci]==t)))) for t in types]
            rest=arng.choice(np.setdiff1d(candidates,required),20-len(required),replace=False)
            known=np.sort(np.r_[required,rest]).tolist();ident=f"{name}-a{len(cases)+1:02d}"
            cases.append({"id":ident,"dataset":name,"known_a":known})
            regimes.append({"dataset":name,"case":ident,"covered_source_types":types,
                "regime":"binary" if name not in ["isolet","libras"] else ("single-type" if len(types)==1 else ("all-types" if len(types)==len(np.unique(typ[y==1])) else "partial-types"))})
    extras={} if groups is None else {"context_molecule":groups[ci],"query_molecule":groups[qi]}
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
            "musk_limit":"row-level inherited molecule labels; no original multiple-instance evaluation claim" if name=="musk-two" else None})
    dest.mkdir()
    for name,d in [("manifest.json",manifest),("cases.json",cases)]: (dest/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
    p=ROOT/"benchmarks/registry.json";r=json.loads(p.read_text());assert P not in [g["id"] for g in r["protocols"]]
    r["protocols"].append({"id":P,"manifest":f"benchmarks/{P}/manifest.json","datasets":len(prepared),"cases":len(cases)})
    r["physical_frozen_tables"]+=len(prepared)
    for s in CFG["sources"]:
        raw=ROOT/"artifacts/data/raw"/s["dataset"];files=[f for f in raw.rglob("*") if f.is_file()]
        r["collections"]["raw"].append({"id":s["dataset"],"path":str(raw.relative_to(ROOT)),"files":len(files),"bytes":sum(f.stat().st_size for f in files)})
    p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
    for name,d in [("meta-confirmation-data.json",evidence),("meta-confirmation-case-regimes.json",regimes)]:
        (A/"evidence"/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
    print("FROZEN",P,len(prepared),len(cases))
    for s in evidence:print(s["dataset"],s["context_rows"],s["query_rows"],s["columns"],s["context_positives"],s["query_positives"])
if __name__=="__main__":main()
