"""Freeze the prelisted three binary sources with separate evaluator-only truth."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from freeze_industrial import encode

ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
PROTOCOL="sensor-20a-v1";SEED=20261112

def wilt():
    raw=ROOT/"artifacts/data/raw/wilt/uci-20261112"
    train,test=[pd.read_csv(raw/name) for name in ["training.csv","testing.csv"]]
    cy,ty=[(f.pop("class").astype(str).str.strip()=="w").to_numpy(int) for f in [train,test]]
    x=pd.concat([train,test],ignore_index=True);y=np.r_[cy,ty]
    assert len(train)==4339 and len(test)==500 and cy.sum()==74
    return x,y,np.arange(len(train)),np.arange(len(train),len(x)),{
        "split":"official training/testing files; image segments from the same source scene",
        "metadata_discrepancy":"UCI num_instances=4889; actual CSVs=4339+500=4839, matching the detailed file description",
        "spatial_group_independence":"segment coordinates/group identifiers unavailable; not asserted"}

def ozone():
    raw=ROOT/"artifacts/data/raw/ozone-eight-hour/uci-20261112/eighthr.data"
    frame=pd.read_csv(raw,header=None,na_values=["?"])
    assert frame.shape==(2534,74)
    assert sum(bool(line.strip()) for line in raw.read_text().splitlines())==len(frame)
    dates=pd.to_datetime(frame.iloc[:,0],format="%m/%d/%Y")
    order=np.argsort(dates.to_numpy(),kind="stable")
    x=frame.iloc[:,1:-1].apply(pd.to_numeric);y=frame.iloc[:,-1].to_numpy(int)
    cut=int(.7*len(frame));ci,qi=order[:cut],order[cut+7:]
    assert dates.iloc[ci].max()<dates.iloc[qi].min()
    return x,y,ci,qi,{"split":"date-sorted first70% context, next7 observations purged, remainder query",
        "metadata_discrepancy":"collection metadata and onehr.names list2536; actual eighthr.data has2534 complete74-field records, onehr.data has2536",
        "date_id_used_as_feature":False,"only_eight_hour_target":True,
        "context_date_end":str(dates.iloc[ci].max().date()),"query_date_start":str(dates.iloc[qi].min().date())}

def ionosphere():
    raw=ROOT/"artifacts/data/raw/ionosphere/uci-20261112/ionosphere.data"
    frame=pd.read_csv(raw,header=None);x=frame.iloc[:,:-1];y=(frame.iloc[:,-1]=="b").to_numpy(int)
    assert x.shape==(351,34)
    order=np.random.default_rng(SEED).permutation(len(x));cut=int(.7*len(x))
    return x,y,np.sort(order[:cut]),np.sort(order[cut:]),{
        "split":"fixed feature-only random70/30 membership; original row order within each part",
        "original_paper_split_reproduced":False,"physical_labels":"bad returns vs good returns; binary anomaly role"}

def main():
    dest=ROOT/"benchmarks"/PROTOCOL;assert not dest.exists()
    prepared={name:fn() for name,fn in [("wilt",wilt),("ozone-eight-hour",ozone),("ionosphere",ionosphere)]}
    manifest={"schema_version":1,"protocol":PROTOCOL,"datasets":{}};cases=[];evidence=[]
    for j,(name,(frame,y,ci,qi,info)) in enumerate(prepared.items()):
        # Exclude feature-equivalent cross-split records without using query labels.
        context_hash=pd.util.hash_pandas_object(frame.iloc[ci],index=False).to_numpy()
        before=len(qi);qi=qi[~np.isin(pd.util.hash_pandas_object(frame.iloc[qi],index=False).to_numpy(),context_hash)]
        x,q,spec=encode(frame.iloc[ci],frame.iloc[qi]);cy,ty=y[ci],y[qi]
        assert cy.sum()>=20 and 0<ty.sum()<len(ty) and not np.intersect1d(ci,qi).size
        assert np.isfinite(x).all() and np.isfinite(q).all()
        path=ROOT/"artifacts/data/frozen"/PROTOCOL/name;assert not path.exists();path.mkdir(parents=True)
        np.savez_compressed(path/"features.npz",context=x,query=q)
        np.savez_compressed(path/"evaluation_only.npz",train_y=cy,test_y=ty,
            train_type=np.where(cy==1,name,"reference-normal"),test_type=np.where(ty==1,name,"reference-normal"),
            context_raw_rows=ci,query_raw_rows=qi)
        support=path/"support";support.mkdir()
        (support/"preprocessing.json").write_text(json.dumps(spec,indent=2)+"\n")
        positives=np.flatnonzero(cy)
        for k in range(6):
            known=np.sort(np.random.default_rng(SEED+j*100+k+410).choice(positives,20,replace=False)).tolist()
            cases.append({"id":f"{name}-a{k+1:02d}","dataset":name,"known_a":known})
        entry={"features":str((path/"features.npz").relative_to(ROOT)),"evaluation":str((path/"evaluation_only.npz").relative_to(ROOT)),
            "context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],"origin":f"artifacts/data/raw/{name}/uci-20261112/source.zip"}
        manifest["datasets"][name]=entry
        evidence.append({"dataset":name,**entry,**info,"context_positives":int(cy.sum()),"query_positives":int(ty.sum()),
            "excluded_query_feature_duplicates":before-len(qi),"a_per_case":20,"confirmed_normal_labels":0,
            "a_draws":6,"binary_anomaly_type":True,"query_labels_used_for_split_or_preprocessing":False})
    dest.mkdir()
    for file,data in [("manifest.json",manifest),("cases.json",cases)]:
        (dest/file).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    p=ROOT/"benchmarks/registry.json";r=json.loads(p.read_text())
    assert PROTOCOL not in [g["id"] for g in r["protocols"]]
    r["protocols"].append({"id":PROTOCOL,"manifest":f"benchmarks/{PROTOCOL}/manifest.json","datasets":3,"cases":18})
    r["physical_frozen_tables"]+=3
    for name in prepared:
        raw=ROOT/"artifacts/data/raw"/name;files=[f for f in raw.rglob("*") if f.is_file()]
        r["collections"]["raw"].append({"id":name,"path":str(raw.relative_to(ROOT)),"files":len(files),"bytes":sum(f.stat().st_size for f in files)})
    p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
    (A/"evidence/sensor-data.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(evidence,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
