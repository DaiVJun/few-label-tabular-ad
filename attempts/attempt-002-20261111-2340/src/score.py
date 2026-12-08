"""Feature-only scorer. Evaluation runs in a separate process."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.benchmark import deny_truth, manifest, load_cases
from src.baselines.run import run_dataset, identity
from fusion import candidates

sys.addaudithook(deny_truth)
ATTEMPT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True)
    parser.add_argument("--run", default="fixed-fusion")
    parser.add_argument("--allow-baseline-run", action="store_true")
    args = parser.parse_args()
    config = json.loads((ATTEMPT / "configs/protocol.json").read_text())
    out = ROOT / "artifacts/runs" / ATTEMPT.name / args.run / args.panel
    for group in config["panels"][args.panel]:
        protocol = group["protocol"]
        for name in group["datasets"] or manifest(protocol)["datasets"]:
            target = out / protocol / name
            if (target / "receipt.json").exists():
                print("exists", protocol, name, flush=True)
                continue
            start = time.monotonic()
            values = run_dataset(protocol, name, config["baselines"], cache_only=not args.allow_baseline_run)
            result = candidates(values)
            assert set(result) == set(config["candidates"])
            for key, score in result.items():
                assert score.shape == values["tabicl"].shape and np.isfinite(score).all(), key
            target.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target / "scores.npz", **result)
            receipt = {"protocol": protocol, "dataset": name, "cases": load_cases(protocol,name),
                       "inputs": {m:identity(protocol,name,m) for m in config["baselines"]},
                       "candidates":config["candidates"],"seconds":time.monotonic()-start,
                       "evaluation_read":False,"query_rank_calibration":"unlabeled mid-rank"}
            (target / "receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
            print(protocol, name, round(receipt["seconds"],3), flush=True)


if __name__ == "__main__":
    main()
