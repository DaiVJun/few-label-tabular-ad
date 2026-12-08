"""Create independent20A identities from registered public source banks, feature-only row order."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];ATTEMPT=Path(__file__).resolve().parents[1]
PROTOCOL="family-confirmation-v1";SEED=20261112
def main():
    dest=ROOT/"benchmarks"/PROTOCOL
    assert not dest.exists()
    prepared=[]
    for j,name in enumerate(["pendigits","satellite","shuttle"]):
        parent=ROOT/"artifacts/data/frozen/auxiliary-banks-v1"/("aux-"+name)
        with np.load(parent/"features.npz",allow_pickle=False) as f:x,q=f["context"],f["query"]
        with np.load(parent/"evaluation_only.npz",allow_pickle=False) as f:e={k:f[k] for k in f.files}
        assert set(e)=={"train_y","test_y","train_type","test_type"}
        assert len(x)==len(e["train_y"]) and len(q)==len(e["test_y"])
        assert np.sum(e["train_y"])>=20 and 0<np.sum(e["test_y"])<len(q)
        assert np.isfinite(x).all() and np.isfinite(q).all()
        rng=np.random.default_rng(SEED+900+j)
        ci,qi=rng.permutation(len(x)),rng.permutation(len(q))
        cy,ct=e["train_y"][ci],e["train_type"][ci]
        types,counts=np.unique(ct[cy==1],return_counts=True)
        eligible=types[counts>=20];cases=[]
        for kind in eligible:
            for repeat in range(2):
                known=np.sort(np.random.default_rng(SEED+3000+j*100+len(cases)).choice(np.flatnonzero((cy==1)&(ct==kind)),20,replace=False))
                cases.append({"id":f"{name}-a{len(cases)+1:02d}","dataset":name,"known_a":known.tolist()})
        for repeat in range(3):
            r=np.random.default_rng(SEED+5000+j*100+repeat)
            base=np.array([r.choice(np.flatnonzero((cy==1)&(ct==k))) for k in types])
            pool=np.setdiff1d(np.flatnonzero(cy==1),base)
            known=np.sort(np.r_[base,r.choice(pool,20-len(base),replace=False)])
            cases.append({"id":f"{name}-a{len(cases)+1:02d}","dataset":name,"known_a":known.tolist()})
        prepared.append((name,parent,x[ci],q[qi],e,ci,qi,cases,types,counts,eligible))
    manifest={"schema_version":1,"protocol":PROTOCOL,"datasets":{}};allcases=[];evidence=[]
    for name,parent,x,q,e,ci,qi,cases,types,counts,eligible in prepared:
        path=ROOT/"artifacts/data/frozen"/PROTOCOL/name;assert not path.exists();path.mkdir(parents=True)
        np.savez_compressed(path/"features.npz",context=x,query=q)
        np.savez_compressed(path/"evaluation_only.npz",train_y=e["train_y"][ci],train_type=e["train_type"][ci],
            test_y=e["test_y"][qi],test_type=e["test_type"][qi],context_parent_rows=ci,query_parent_rows=qi)
        entry={"features":str((path/"features.npz").relative_to(ROOT)),"evaluation":str((path/"evaluation_only.npz").relative_to(ROOT)),
               "context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],"origin":str((parent/"features.npz").relative_to(ROOT))}
        manifest["datasets"][name]=entry;allcases.extend(cases)
        evidence.append({"dataset":name,**entry,"independent_project_source":False,
            "source_role":"already registered auxiliary source, not used by current method development; final method loads no source-trained heads",
            "split":"same physical context/query membership and features as parent; independent fixed feature-only row permutations remove original label-block order",
            "feature_preprocessing":"inherited registered source representation, no new transform; not original raw benchmark protocol replication",
            "a_rule":"two single-type draws for every context anomaly type with at least20 members, plus3 draws covering each available context anomaly type at least once",
            "eligible_single_types":eligible.tolist(),"context_anomaly_types":types.tolist(),"context_type_counts":counts.tolist(),
            "cases":len(cases),"known_a":20,"confirmed_normals":0,"new_physical_version_reason":"new A identity and row order; public cache isolation; no parent task modified"})
    dest.mkdir()
    for name,data in [("manifest.json",manifest),("cases.json",allcases)]:(dest/name).write_text(json.dumps(data,indent=2)+"\n")
    f=ROOT/"benchmarks/registry.json";r=json.loads(f.read_text());assert PROTOCOL not in [p["id"] for p in r["protocols"]]
    r["protocols"].append({"id":PROTOCOL,"manifest":f"benchmarks/{PROTOCOL}/manifest.json","datasets":3,"cases":len(allcases)})
    r["physical_frozen_tables"]+=3;f.write_text(json.dumps(r,indent=2,ensure_ascii=False)+"\n")
    (ATTEMPT/"evidence/family-data.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print("FROZEN_FAMILY_INPUTS",len(allcases),[(e["dataset"],e["cases"]) for e in evidence],flush=True)
if __name__=="__main__":main()
