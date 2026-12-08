"""Complete supported supplementary baselines through the frozen public API."""
import argparse,json,time
import torch
import dual_score as core

parser=argparse.ArgumentParser();parser.add_argument("--panel",default="state-confirmation");parser.add_argument("--dataset");args=parser.parse_args()
torch.set_num_threads(4)
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
methods=["rosas","extra-trees","lightgbm","isolation-forest","lof"]
evidence=core.ATTEMPT/"evidence"/("expanded-baselines-"+args.panel+".json")
rows=json.loads(evidence.read_text())["rows"] if evidence.exists() else []
for group in config["panels"][args.panel]:
    protocol=group["protocol"]
    for name in group["datasets"] or core.manifest(protocol)["datasets"]:
        if args.dataset and name!=args.dataset:continue
        if any(r["protocol"]==protocol and r["dataset"]==name for r in rows):
            core.run_dataset(protocol,name,methods,cache_only=True);continue
        start=time.monotonic()
        core.run_dataset(protocol,name,methods,cache_only=False)
        rows.append({"protocol":protocol,"dataset":name,"seconds":time.monotonic()-start,
                     "identities":{m:core.identity(protocol,name,m) for m in methods}})
        (core.ATTEMPT/"evidence"/("expanded-baselines-"+args.panel+".json")).write_text(json.dumps(
            {"evaluation_read":False,"methods":methods,"full_public_schedules":True,"rows":rows},indent=2)+"\n")
        print("EXPANDED_BASELINES",name,round(time.monotonic()-start,2),flush=True)
