"""Fresh integrated API replay on each cold source firstA; main definition unchanged, no truth access."""
import argparse,json,time,gc
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases
from dual_vote_detector import DualEvidenceDetector
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/dual-vote-confirmation.json").read_text())
items=[(cfg["protocol"],r["dataset"]) for r in cfg["sources"]]
for p,n in items[args.shard::2]:
 out=ROOT/"artifacts/runs"/ATTEMPT.name/"dual-vote/api-confirmation"/p/n
 if (out/"receipt.json").exists():continue
 x,q=load_features(p,n);case=load_cases(p,n)[0]
 with np.load(ROOT/"artifacts/runs"/ATTEMPT.name/"dual-vote/confirmation"/p/n/"scores.npz",allow_pickle=False) as f:reference=f["primary"][0]
 start=time.monotonic();fresh=DualEvidenceDetector().detect(x,case["known_a"],q);elapsed=time.monotonic()-start
 perm=np.random.default_rng(20261112).permutation(len(q));scrambled=DualEvidenceDetector().detect(x,case["known_a"],q[perm]);restored=np.empty_like(scrambled);restored[perm]=scrambled
 delta=float(np.abs(fresh-reference).max());permutation_delta=float(np.abs(restored-fresh).max());assert delta<1e-5 and permutation_delta<1e-5,(n,delta,permutation_delta)
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",fresh=fresh,restored=restored)
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"case_id":case["id"],"known_a":case["known_a"],"cache_max_difference":delta,"query_permutation_max_difference":permutation_delta,"primary_fresh_seconds":elapsed,"seconds":time.monotonic()-start,"evaluation_read":False},indent=2)+"\n")
 gc.collect();torch.cuda.empty_cache();print("DUAL_API_REPLAY",n,delta,permutation_delta,round(elapsed,2),flush=True)
