"""Separate state score ordering and probability marginal in the fixed readout."""
import argparse,json
import numpy as np
from scipy.stats import rankdata
import dual_score as core
parser=argparse.ArgumentParser();parser.add_argument("--panel",default="state-confirmation");args=parser.parse_args()
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name
def transfer(order,values):
    r=(rankdata(order,method="average")-.5)/len(order)
    result=np.quantile(values,r,method="linear")+1e-10*r
    assert np.array_equal(rankdata(order,method="average"),rankdata(result,method="average"))
    return result
def mean(*scores):return np.stack(scores).astype(float).mean(0)
for group in config["panels"][args.panel]:
    protocol=group["protocol"]
    for name in group["datasets"]:
        public=core.run_dataset(protocol,name,["tabicl","tabpfn3"],cache_only=True)
        native,pfn=public["tabicl"],public["tabpfn3"]
        with np.load(base/"contrast-validation"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:
            state=f["contrast-only"]
        values={"state-marginal-native-order":[],"state-order-native-marginal":[]}
        for n,p,s in zip(native,pfn,state):
            values["state-marginal-native-order"].append(mean(n,p,transfer(n,s)))
            values["state-order-native-marginal"].append(mean(n,p,transfer(s,n)))
        values={k:np.stack(v) for k,v in values.items()}
        out=base/"contrast-readout-controls"/args.panel/protocol/name;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"scores.npz",**values)
        (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"evaluation_read":False,
            "new_model_calls":0,"target_updates":0,"rank_identity_asserted_each_case":True,"strict_monotonic_term":1e-10,
            "scope":"post-scoring,pre-metric explanatory controls; not alternative selected main",
            "uses_unlabeled_query_ranks":True,"main_uses_query_ranking":False,
            "inputs":"current-attempt sealed state and matched public native predictions"})+"\n")
