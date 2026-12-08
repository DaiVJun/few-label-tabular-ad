"""Fill supported publicCPU profiles unchanged; independent of candidate GPU scoring."""
import argparse,json
import torch
torch.set_num_threads(4)
from dual_score import ATTEMPT,run_dataset
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/vote-confirmation-sources.json").read_text())
for s in cfg["sources"][args.shard::2]:
 run_dataset(cfg["protocol"],s["dataset"],["deep-sad","rosas","extra-trees","lightgbm","isolation-forest","lof"],cache_only=False)
 print("VOTE_CPU_BASELINES_SEALED",s["dataset"],flush=True)
