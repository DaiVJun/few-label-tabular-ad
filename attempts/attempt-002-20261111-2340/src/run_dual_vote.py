"""Run the frozen detector for one registered same20A task, without evaluation truth or cache lookup."""
import argparse,json,time
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases
from dual_vote_detector import DualEvidenceDetector
parser=argparse.ArgumentParser();parser.add_argument("--protocol",required=True);parser.add_argument("--dataset",required=True);parser.add_argument("--case",required=True);args=parser.parse_args()
cases=[c for c in load_cases(args.protocol,args.dataset) if c["id"]==args.case];assert len(cases)==1
case=cases[0];context,query=load_features(args.protocol,args.dataset);start=time.monotonic()
score=DualEvidenceDetector().detect(context,case["known_a"],query)
out=ROOT/"artifacts/runs"/ATTEMPT.name/"dual-vote/manual"/args.protocol/args.dataset/args.case;out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out/"scores.npz",score=score)
receipt={"protocol":args.protocol,"dataset":args.dataset,"case":args.case,"known_a":case["known_a"],"query_rows":len(query),"evaluation_read":False,"seconds":time.monotonic()-start,"scores":str((out/"scores.npz").relative_to(ROOT))}
(out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n");print(json.dumps(receipt))
