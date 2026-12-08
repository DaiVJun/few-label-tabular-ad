"""Fresh-task queue for the additional frozen calibration controls only."""
import argparse,json,subprocess,sys
from project_paths import ROOT,PROJECT,RUNS
parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);args=parser.parse_args();cfg=json.loads((PROJECT/'configs/final-repeat-panel.json').read_text());logs=RUNS/'final-calibration-controls/logs';logs.mkdir(parents=True,exist_ok=True)
for task in cfg['tasks'][args.shard::2]:
 if (RUNS/'final-calibration-controls'/task['protocol']/task['dataset']/'receipt.json').exists():continue
 log=logs/(task['case']+'.log');print('CASE_START final-calibration',task['case'],flush=True)
 with log.open('w') as f:r=subprocess.run([sys.executable,str(PROJECT/'src/run_final_calibration_controls.py'),'--case',task['case']],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
 if r.returncode:print(log.read_text()[-4000:],flush=True);raise SystemExit(r.returncode)
 print('CASE_DONE final-calibration',task['case'],flush=True)
