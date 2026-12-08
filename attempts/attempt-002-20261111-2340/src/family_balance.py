"""Equalize foundation-family mass while retaining two TabICL label-state views."""
import argparse,json
import numpy as np
import dual_score as core
from ensemble import rank_mean
parser=argparse.ArgumentParser();parser.add_argument("--confirmation",action="store_true");parser.add_argument("--panel");args=parser.parse_args()
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
panels=[args.panel or "state-confirmation"] if args.confirmation else ["development","confirmation","second-confirmation","fresh","foundation-confirmation","foundation-extension","stress"]
base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name
for panel in panels:
    for group in config["panels"][panel]:
        protocol=group["protocol"]
        for name in group["datasets"] or core.manifest(protocol)["datasets"]:
            public=core.run_dataset(protocol,name,["tabicl","tabpfn3"],cache_only=True)
            n,p=public["tabicl"],public["tabpfn3"]
            if args.confirmation:
                with np.load(base/"contrast-validation"/panel/protocol/name/"scores.npz",allow_pickle=False) as f:
                    t,o,v=f["contrast-state"],f["origin-half"],f["matched-norm"]
                    extra,larger=f["same-budget-native"],f["larger-budget-native"]
                    state=f["contrast-only"]
                    additional={k:f[k] for k in ["mean-only","class-center","no-pfn","no-ordinary","contrast-quarter","contrast-three-quarter","view-seed08","view-seed09","contrast-state-rank","native-24"]}
                values={"family-soft":.25*n.astype(float)+.25*state.astype(float)+.5*p.astype(float),"family-origin":.75*o+.25*p,"family-norm":.75*v+.25*p,
                        "family-same-budget":.75*extra+.25*p,"family-larger-budget":.75*larger+.25*p,
                        "native-foundation-prob":np.stack([n,p]).astype(float).mean(0)}
                values.update({"family-mean":.75*additional["mean-only"]+.25*p,"family-center":.75*additional["class-center"]+.25*p,
                    "family-rank":rank_mean(n,state,p,p),"no-pfn":additional["no-pfn"],"no-ordinary":additional["no-ordinary"],
                    "state-only":state,"family-quarter":.75*additional["contrast-quarter"]+.25*p,
                    "family-three-quarter":.75*additional["contrast-three-quarter"]+.25*p,
                    "family-view08":.75*additional["view-seed08"]+.25*p,"family-view09":.75*additional["view-seed09"]+.25*p,
                    "original-threeway":t,"native-24":additional["native-24"]})
                readout=base/"contrast-readout-controls"/panel/protocol/name/"scores.npz"
                if readout.exists():
                    with np.load(readout,allow_pickle=False) as f:
                        values.update({k:.75*f[k]+.25*p for k in f.files})
            else:
                with np.load(base/"state-readout-contrast"/panel/protocol/name/"scores.npz",allow_pickle=False) as f:
                    t,o=f["contrast-half-prob"],f["global-half-prob"]
                with np.load(base/"state-readout-norm"/panel/protocol/name/"scores.npz",allow_pickle=False) as f:v=f["norm-half-prob"]
                with np.load(base/"contrast-state"/panel/protocol/name/"scores.npz",allow_pickle=False) as f:state=f["contrast-half"]
                values={"family-soft":.25*n.astype(float)+.25*state.astype(float)+.5*p.astype(float),"family-origin":.75*o+.25*p,"family-norm":.75*v+.25*p,
                        "native-foundation-prob":np.stack([n,p]).astype(float).mean(0)}
            out=base/"family-balance"/panel/protocol/name;out.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(out/"scores.npz",**values)
            (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"evaluation_read":False,"target_updates":0,
                "new_model_calls":0,"weights":[.25,.25,.5],"reason":"two label states belong to sameTC foundation family; each family receives0.5 total mass",
                "scope":"family-soft selected on54development before any ten-source metric opening; additionalthree before scoring; original original-revision-omitted retained","canonical_main_arithmetic":"direct binary weights(1/4,1/4,1/2) in float64 from raw components"} )+"\n")
