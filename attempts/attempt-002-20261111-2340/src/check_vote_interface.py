"""Fresh end-to-end interface, query-order and query-subset checks; never reads evaluation labels."""
import argparse,json,time
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from vote_detector import VoteAbstentionDetector
from dual_score import ROOT,ATTEMPT,load_features,load_cases
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/vote-confirmation-sources.json").read_text());protocol=cfg["protocol"];detector=VoteAbstentionDetector()
for s in cfg["sources"][args.shard::2]:
 n=s["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"vote-interface"/protocol/n
 if (out/"receipt.json").exists():continue
 sealed=ROOT/"artifacts/runs"/ATTEMPT.name/"pfn-vote/confirmation"/protocol/n
 assert (sealed/"receipt.json").exists(),n
 x,q=load_features(protocol,n);c=load_cases(protocol,n)[0];a=np.asarray(c["known_a"])
 tick=time.monotonic();fresh=detector.detect(x,a,q);elapsed=time.monotonic()-tick
 perm=np.random.default_rng(20261112).permutation(len(q));reorder=detector.detect(x,a,q[perm]);restored=np.empty_like(reorder);restored[perm]=reorder
 take=np.arange(min(32,len(q)));subset=detector.detect(x,a,q[take])
 with np.load(sealed/"scores.npz",allow_pickle=False) as f:expected=f["primary"][0]
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",fresh=fresh,permuted_restored=restored,subset=subset,subset_indices=take)
 row={"dataset":n,"case":c["id"],"context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],"full_pipeline_seconds":elapsed,
  "cache_difference_max":float(np.abs(fresh-expected).max()),"query_permutation_difference_max":float(np.abs(fresh-restored).max()),
  "query_subset_difference_max":float(np.abs(fresh[take]-subset).max()),"cache_changed_queries":int((fresh!=expected).sum()),
  "target_updates":0,"evaluation_read":False,"prediction_cache_used_in_detect":False}
 (out/"receipt.json").write_text(json.dumps(row,indent=2)+"\n");print("VOTE_INTERFACE",json.dumps(row),flush=True)
