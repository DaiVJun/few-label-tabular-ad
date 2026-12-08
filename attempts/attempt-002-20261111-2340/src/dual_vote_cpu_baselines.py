"""Supported publicCPU profiles unchanged, no candidate logic or truth access."""
import argparse,json
import torch
torch.set_num_threads(4)
from dual_score import ATTEMPT,run_dataset
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/dual-vote-confirmation.json").read_text())
for name in cfg["cpu_workers"][args.shard]:
 run_dataset(cfg["protocol"],name,["deep-sad","rosas","extra-trees","lightgbm","isolation-forest","lof"],cache_only=False)
 print("DUAL_CPU_BASELINES_SEALED",name,flush=True)
