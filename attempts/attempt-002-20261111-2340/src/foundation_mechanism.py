"""Compose native controls from current-attempt sealed arrays without loading models."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from ensemble import rank_mean

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth,manifest
from src.baselines.run import load_scores
sys.addaudithook(deny_truth)
A=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument("--panel",required=True);args=parser.parse_args()
config=json.loads((A/"configs/protocol.json").read_text());base=ROOT/"artifacts/runs"/A.name
for group in config["panels"][args.panel]:
    protocol=group["protocol"]
    for name in group["datasets"] or manifest(protocol)["datasets"]:
        early=args.panel in ["development","confirmation"]
        folder=base/("factorial" if early else "ensemble-validation")/args.panel/protocol/name
        with np.load(folder/"scores.npz",allow_pickle=False) as f:
            state=f["native-selected-half" if early else "native-half"]
            random=f["native-random-half"]
            extras={} if early else {"global":f["native-global-dose"],"zero":f["native-zero"]}
        native=load_scores(protocol,name,"tabicl");pfn=load_scores(protocol,name,"tabpfn3")
        values={"foundation-state":rank_mean(native,pfn,state),"random-state-ensemble":rank_mean(native,pfn,random),
                "proxy-state-ensemble":rank_mean(native,pfn,native),"native-foundation-rank":rank_mean(native,pfn),
                "native-foundation-prob":np.stack([native,pfn]).astype(float).mean(0)}
        values.update({k+"-state-ensemble":rank_mean(native,pfn,v) for k,v in extras.items()})
        with np.load(base/"foundation-complement"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:
            assert np.array_equal(values["foundation-state"],f["foundation-state"])
        out=base/"foundation-mechanism"/args.panel/protocol/name;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"scores.npz",**values)
        (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"evaluation_read":False,
          "target_updates":0,"inputs":"own sealed native-state controls and identity-matched public native baselines",
          "existing_foundation_score_exact":True})+"\n")
