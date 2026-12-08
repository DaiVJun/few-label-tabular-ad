"""Compose sealed predictions produced only in the current attempt."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth,manifest
from src.baselines.run import load_scores
from ensemble import combinations

sys.addaudithook(deny_truth)
ATTEMPT=Path(__file__).resolve().parents[1]

parser=argparse.ArgumentParser();parser.add_argument("--panel",required=True);args=parser.parse_args()
config=json.loads((ATTEMPT/"configs/protocol.json").read_text())
run=ROOT/"artifacts/runs"/ATTEMPT.name
for group in config["panels"][args.panel]:
    protocol=group["protocol"]
    for name in group["datasets"] or manifest(protocol)["datasets"]:
        with np.load(run/"dual-evidence"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:
            raw={k:f[k] for k in f.files}
        with np.load(run/"factorial"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:
            dose,native_half,native_random=f["global-matched-dose"],f["native-selected-half"],f["native-random-half"]
        values=combinations(load_scores(protocol,name,"tabicl"),raw["rank-tail"],raw["selected-half"],raw["zero-proxy"],
            raw["random-half"],raw["selected-zero"],dose,native_half,native_random)
        target=run/"ensemble-candidates"/args.panel/protocol/name
        target.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/"scores.npz",**values)
        (target/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"evaluation_read":False,
            "target_updates":0,"source":"sealed current-attempt dual-evidence and factorial scores"})+"\n")
print("composed",args.panel)
