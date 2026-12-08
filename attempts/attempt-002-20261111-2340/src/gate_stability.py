"""Compose prespecified fold repeats for the same task-local teacher gate, no truth."""
import argparse,json
from pathlib import Path
import numpy as np
from gate_score import a_percentile
from dual_score import ROOT,ATTEMPT,load_cases
from src.baselines.run import load_scores
from ensemble import rank_mean

parser=argparse.ArgumentParser();parser.add_argument("--panel",required=True);args=parser.parse_args()
config=json.loads((ATTEMPT/"configs/protocol.json").read_text());base=ROOT/"artifacts/runs"/ATTEMPT.name
for group in config["panels"][args.panel]:
    protocol=group["protocol"]
    for name in group["datasets"]:
        ordinary=load_scores(protocol,name,"tabicl");pfn=load_scores(protocol,name,"tabpfn3")
        proxy=rank_mean(ordinary,pfn,ordinary);cases=load_cases(protocol,name)
        with np.load(base/"foundation-stability"/protocol/name/"scores.npz",allow_pickle=False) as f:
            unconditional={k:f[k] for k in f.files}
        values={};rows=[]
        for seed in [20261108,20261109,20261110]:
            teacher_path=(base/"foundation-validation"/args.panel/"teachers"/protocol/(name+".npz")) if seed==20261108 else (base/"foundation-stability/teachers"/str(seed)/protocol/(name+".npz"))
            with np.load(teacher_path,allow_pickle=False) as f:teacher,fold=f["score"],f["fold"]
            reliability=np.asarray([a_percentile(c["known_a"],teacher,fold) for c in cases]);active=reliability>.5
            values["fold-"+str(seed)]=np.where(active[:,None],unconditional["fold-"+str(seed)],proxy)
            rows.append({"fold_seed":seed,"active":active.tolist(),"a_percentile":reliability.tolist()})
        out=base/"reliability-stability"/protocol/name;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"scores.npz",**values)
        with np.load(base/"reliability-gate"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:
            assert np.array_equal(values["fold-20261108"],f["reliable-foundation-state"])
        (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"evaluation_read":False,
            "target_updates":0,"main_not_reselected":True,"same_given_a_all_variants":True,"rows":rows})+"\n")
