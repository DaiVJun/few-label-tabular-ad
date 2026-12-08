"""Construct two source-new binary 20A/0N tasks; labels leave the feature store."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.io import arff

ROOT=Path(__file__).resolve().parents[3]
ATTEMPT=Path(__file__).resolve().parents[1]
PROTOCOL="industrial-20a-v1"
SEED=20261112


def encode(context,query):
    xparts=[];qparts=[];spec={}
    for col in context.columns:
        x,q=context[col],query[col]
        if pd.api.types.is_numeric_dtype(x):
            median=float(x.median()) if x.notna().any() else 0.
            xparts.append(x.fillna(median).to_numpy(float)[:,None])
            qparts.append(q.fillna(median).to_numpy(float)[:,None])
            missing=bool(x.isna().any())
            if missing:
                xparts.append(x.isna().to_numpy(float)[:,None]);qparts.append(q.isna().to_numpy(float)[:,None])
            spec[col]={"median":median,"missing_indicator":missing}
        else:
            x,q=x.astype(str),q.astype(str);vocab=sorted(x.unique().tolist())
            xparts.append(np.stack([(x==v).to_numpy(float) for v in vocab],axis=1))
            qparts.append(np.stack([(q==v).to_numpy(float) for v in vocab],axis=1))
            spec[col]={"categories":vocab,"unknown":"all-zero"}
    return np.concatenate(xparts,axis=1),np.concatenate(qparts,axis=1),spec


def select_indices(length,cap,seed):
    return np.sort(np.random.default_rng(seed).choice(length,min(cap,length),replace=False))


def aps():
    raw=ROOT/"artifacts/data/raw/aps-scania/uci-20261112"
    frames=[]
    for file in ["aps_failure_training_set.csv","aps_failure_test_set.csv"]:
        with (raw/file).open() as f:
            header=next(i for i,line in enumerate(f) if line.startswith("class,"))
        frames.append(pd.read_csv(raw/file,skiprows=header,na_values=["na"]))
    train,test=frames
    tr_y=(train.pop("class")=="pos").to_numpy(int)
    te_y=(test.pop("class")=="pos").to_numpy(int)
    assert len(train)==60000 and len(test)==16000 and tr_y.sum()==1000
    ci=select_indices(len(train),2200,SEED)
    # Feature-equivalent rows never appear on both sides of this frozen task.
    hashes=pd.util.hash_pandas_object(train.iloc[ci],index=False).to_numpy()
    query_hash=pd.util.hash_pandas_object(test,index=False).to_numpy()
    eligible=np.flatnonzero(~np.isin(query_hash,hashes))
    qi=eligible[select_indices(len(eligible),1000,SEED+1)]
    x,q,spec=encode(train.iloc[ci],test.iloc[qi])
    return x,q,tr_y[ci],te_y[qi],ci,qi+len(train),spec,{"split":"official train/test, uniform caps 2200/1000", "excluded_query_feature_duplicates":len(test)-len(eligible),"context_cap_label_stratified":False}


def seismic():
    raw=ROOT/"artifacts/data/raw/seismic-bumps/uci-20261112/seismic-bumps.arff"
    records,_=arff.loadarff(raw)
    frame=pd.DataFrame(records)
    y=(frame.pop("class")==b"1").to_numpy(int)
    cut=int(len(frame)*.7)
    ci=np.arange(cut);qi=np.arange(cut+8,len(frame))
    hashes=pd.util.hash_pandas_object(frame.iloc[ci],index=False).to_numpy()
    before=len(qi)
    qi=qi[~np.isin(pd.util.hash_pandas_object(frame.iloc[qi],index=False).to_numpy(),hashes)]
    x,q,spec=encode(frame.iloc[ci],frame.iloc[qi])
    return x,q,y[ci],y[qi],ci,qi,spec,{"split":"original row order 70% context, next 8 rows purged, remainder query", "excluded_query_feature_duplicates":before-len(qi),"time_and_mine_ids":"unavailable; original order is not asserted to identify independent mines or timestamps"}


def main():
    destination=ROOT/"benchmarks"/PROTOCOL
    assert not destination.exists(),"Frozen protocol already exists; do not replace it"
    prepared={name:fn() for name,fn in [("aps-scania",aps),("seismic-bumps",seismic)]}
    manifest={"schema_version":1,"protocol":PROTOCOL,"datasets":{}}
    cases=[];evidence=[]
    for j,(name,(x,q,cy,y,ci,qi,spec,info)) in enumerate(prepared.items()):
        assert np.isfinite(x).all() and np.isfinite(q).all() and x.shape[1]==q.shape[1]
        assert cy.sum()>=20 and 0<y.sum()<len(y) and not np.intersect1d(ci,qi).size
        path=ROOT/"artifacts/data/frozen"/PROTOCOL/name
        assert not path.exists()
        path.mkdir(parents=True)
        np.savez_compressed(path/"features.npz",context=x,query=q)
        np.savez_compressed(path/"evaluation_only.npz",test_y=y,test_type=np.where(y==1,name,"reference-normal"),
            train_type=np.where(cy==1,name,"reference-normal"),context_raw_rows=ci,query_raw_rows=qi)
        support=path/"support";support.mkdir()
        (support/"preprocessing.json").write_text(json.dumps(spec,indent=2)+"\n")
        positives=np.flatnonzero(cy)
        for k in range(6):
            known=np.sort(np.random.default_rng(SEED+j*100+k+10).choice(positives,20,replace=False)).tolist()
            cases.append({"id":f"{name}-a{k+1:02d}","dataset":name,"known_a":known})
        entry={"features":str((path/"features.npz").relative_to(ROOT)),"evaluation":str((path/"evaluation_only.npz").relative_to(ROOT)),
            "context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],"origin":f"artifacts/data/raw/{name}/uci-20261112/source.zip"}
        manifest["datasets"][name]=entry
        evidence.append({"dataset":name,**entry,**info,"context_positives":int(cy.sum()),"query_positives":int(y.sum()),
            "confirmed_normal_labels":0,"a_per_case":20,"binary_anomaly_type":True,"preprocessing":"context-only numeric median + context-missing flags or one-hot categories; no model-specific scaling"})
    destination.mkdir()
    for file,value in [("manifest.json",manifest),("cases.json",cases)]:
        (destination/file).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    registry=ROOT/"benchmarks/registry.json";r=json.loads(registry.read_text())
    assert PROTOCOL not in [g["id"] for g in r["protocols"]]
    r["protocols"].append({"id":PROTOCOL,"manifest":f"benchmarks/{PROTOCOL}/manifest.json","datasets":2,"cases":12})
    r["physical_frozen_tables"]+=2
    for name in prepared:
        raw=ROOT/"artifacts/data/raw"/name
        files=[p for p in raw.rglob("*") if p.is_file()]
        r["collections"]["raw"].append({"id":name,"path":str(raw.relative_to(ROOT)),"files":len(files),"bytes":sum(p.stat().st_size for p in files)})
    registry.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
    (ATTEMPT/"evidence/industrial-data.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(evidence,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
