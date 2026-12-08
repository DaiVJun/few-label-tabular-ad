"""Fixed structural foundation-model complements on current-attempt scores."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth,manifest
from src.baselines.run import load_scores
from ensemble import rank_mean

sys.addaudithook(deny_truth)
ATTEMPT=Path(__file__).resolve().parents[1]


def combinations(native,pfn,state,tail):
    return {"foundation-state":rank_mean(native,pfn,state),
        "foundation-state-prob":np.stack([native,pfn,state]).astype(float).mean(0),
        "foundation-prior-state-prob":np.stack([native,pfn,state,tail]).astype(float).mean(0),
        "foundation-prior-state":rank_mean(native,pfn,state,tail),
        "foundation-prior":rank_mean(native,pfn,tail),
        "native-foundation-rank":rank_mean(native,pfn),
        "native-foundation-prob":np.stack([native,pfn]).astype(float).mean(0),
        "native-state-pair":rank_mean(native,state),"prior-state-parent":rank_mean(native,state,tail)}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--panel",required=True);args=parser.parse_args()
    config=json.loads((ATTEMPT/"configs/protocol.json").read_text());base=ROOT/"artifacts/runs"/ATTEMPT.name
    for group in config["panels"][args.panel]:
        protocol=group["protocol"]
        for name in group["datasets"] or manifest(protocol)["datasets"]:
            if args.panel in ["development","confirmation"]:
                with np.load(base/"dual-evidence"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:tail=f["rank-tail"]
                with np.load(base/"factorial"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:state=f["native-selected-half"]
            else:
                with np.load(base/"ensemble-validation"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:tail,state=f["tail-head"],f["native-half"]
            values=combinations(load_scores(protocol,name,"tabicl"),load_scores(protocol,name,"tabpfn3"),state,tail)
            path=base/"foundation-complement"/args.panel/protocol/name;path.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path/"scores.npz",**values)
            (path/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"evaluation_read":False,
                "target_updates":0,"source":"current-attempt sealed native/state/tail and matched public TabPFN3"})+"\n")


if __name__=="__main__":main()
