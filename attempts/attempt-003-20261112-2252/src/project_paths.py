"""Paths for the attempt-003; no other attempt/project runtime inputs."""
import argparse
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
RUNS = ROOT / "artifacts/runs" / PROJECT.name

def evaluation_output():
    parser = argparse.ArgumentParser(description="Rebuild selected-method result tables from sealed predictions.")
    parser.add_argument("--output-root", type=Path, help="Result directory relative to repository root; default: this project/results")
    args = parser.parse_args()
    return PROJECT / "results" if args.output_root is None else ROOT / args.output_root
