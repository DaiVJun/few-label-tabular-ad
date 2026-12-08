"""Task-local A evidence controls whether the unsupervised risk state is used."""
import argparse,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth,load_cases,manifest
sys.addaudithook(deny_truth)
A=Path(__file__).resolve().parents[1]

def a_percentile(known,teacher,fold):
    known=np.asarray(known);u=np.setdiff1d(np.arange(len(teacher)),known)
    ranks=[]
    for i in known:
        values=teacher[u[fold[u]==fold[i]]]
        assert len(values)
        ranks.append(((values<teacher[i]).sum()+.5*(values==teacher[i]).sum())/len(values))
    return float(np.mean(ranks))

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--panel",required=True);args=parser.parse_args()
    config=json.loads((A/"configs/protocol.json").read_text());base=ROOT/"artifacts/runs"/A.name
    late=args.panel in ["foundation-confirmation","foundation-extension"]
    for group in config["panels"][args.panel]:
        protocol=group["protocol"]
        for name in group["datasets"] or manifest(protocol)["datasets"]:
            input_run="foundation-validation" if late else "foundation-mechanism"
            with np.load(base/input_run/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:
                state,proxy,random=f["foundation-state"],f["proxy-state-ensemble"],f["random-state-ensemble"]
                controls=["native-24","native-foundation-rank","native-foundation-prob","matched-native-ensemble","native-budget-ensemble","no-pfn-state","no-ordinary-state","probability-state-ensemble","global-state-ensemble","random-state-ensemble","zero-state-ensemble"]
                values={k:f[k] for k in f.files if k in controls}
            teacher_run="foundation-validation" if late else ("dual-evidence" if args.panel in ["development","confirmation"] else "ensemble-validation")
            with np.load(base/teacher_run/args.panel/"teachers"/protocol/(name+".npz"),allow_pickle=False) as f:
                teacher,fold=f["score"],f["fold"]
            permuted=teacher[np.random.default_rng(20261108).permutation(len(teacher))]
            reliability=np.asarray([a_percentile(c["known_a"],teacher,fold) for c in load_cases(protocol,name)])
            random_reliability=np.asarray([a_percentile(c["known_a"],permuted,fold) for c in load_cases(protocol,name)])
            active=reliability>.5;random_active=random_reliability>.5
            values.update({"reliable-foundation-state":np.where(active[:,None],state,proxy),
                           "reverse-reliability-gate":np.where(active[:,None],proxy,state),
                           "random-position-gate":np.where(random_active[:,None],state,proxy),
                           "reliable-random-state":np.where(active[:,None],random,proxy),
                           "foundation-state":state,"proxy-state-ensemble":proxy})
            for source,target in [("global-state-ensemble","reliable-global-state"),("zero-state-ensemble","reliable-zero-state"),("matched-native-ensemble","reliable-member-ensemble")]:
                if source in values:values[target]=np.where(active[:,None],values[source],proxy)
            out=base/"reliability-gate"/args.panel/protocol/name;out.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(out/"scores.npz",**values)
            with np.load(base/teacher_run/args.panel/protocol/name/"masks.npz",allow_pickle=False) as f:
                np.savez_compressed(out/"masks.npz",selected=f["selected"]&active[:,None],random=f["random"]&active[:,None])
            rows=[{"case":case["id"],"known_a":case["known_a"],"a_percentile":float(r),"active":bool(on),"random_a_percentile":float(rr),"random_active":bool(ro)}
                  for case,r,on,rr,ro in zip(load_cases(protocol,name),reliability,active,random_reliability,random_active)]
            (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"gate_rows":rows,
                "evaluation_read":False,"target_updates":0,"given_a":20,"confirmed_normals":0,
                "query_inputs_used_for_gate":False,"cross_task_information":False},indent=2)+"\n")
            print("GATED",name,int(active.sum()),"/",len(active),flush=True)
if __name__=="__main__":main()
