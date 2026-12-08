from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT.parents[1]
RUNS=ROOT/'artifacts/runs'/PROJECT.name
