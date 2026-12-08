"""Score-readout controls on opened sources; no labels are available here."""
import argparse,json
import numpy as np
import dual_score as core
from ensemble import rank_mean

parser=argparse.ArgumentParser();parser.add_argument("--kind",choices=["contrast","norm"],required=True);args=parser.parse_args()
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
panels=["development","confirmation","second-confirmation","fresh","foundation-confirmation","foundation-extension","stress"]
base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name
states={"contrast-state":["contrast-half","mean-half","class-center"],"uniform-state":["global-half","global-zero"]} if args.kind=="contrast" else {"norm-control":["norm-half","norm-center"]}
for panel in panels:
    for group in config["panels"][panel]:
        protocol=group["protocol"]
        for name in group["datasets"] or core.manifest(protocol)["datasets"]:
            public=core.run_dataset(protocol,name,["tabicl","tabpfn3"],cache_only=True)
            native,pfn=public["tabicl"],public["tabpfn3"]
            values={"native-foundation-rank":rank_mean(native,pfn),"native-foundation-prob":np.stack([native,pfn]).astype(float).mean(0)}
            for run,keys in states.items():
                with np.load(base/run/panel/protocol/name/"scores.npz",allow_pickle=False) as f:
                    for key in keys:
                        state=f[key]
                        values[key+"-rank"]=rank_mean(native,pfn,state)
                        values[key+"-prob"]=np.stack([native,pfn,state]).astype(float).mean(0)
            out=base/("state-readout-"+args.kind)/panel/protocol/name;out.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(out/"scores.npz",**values)
            (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"evaluation_read":False,"new_model_calls":0,
                "scope":"all54 are development","native_identity":core.identity(protocol,name,"tabicl"),"pfn_identity":core.identity(protocol,name,"tabpfn3"),
                "inputs":"sealed raw state predictions from this attempt"})+"\n")
