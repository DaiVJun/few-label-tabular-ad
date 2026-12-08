"""Fresh-process queue for the frozen repeat confirmation only."""
import argparse,json,subprocess,sys,time
from project_paths import ROOT,PROJECT,RUNS
parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);parser.add_argument('--panel',default='configs/repeat-panel.json');parser.add_argument('--selection',default='configs/selected-reference.json');parser.add_argument('--folder',default='confirmation');args=parser.parse_args()
cfg=json.loads((PROJECT/args.panel).read_text());logs=RUNS/args.folder/'logs';logs.mkdir(parents=True,exist_ok=True)
for task in cfg['tasks'][args.shard::2]:
 if (RUNS/args.folder/task['protocol']/task['dataset']/'receipt.json').exists():continue
 log=logs/(task['case']+'.log');print('CASE_START confirmation',task['case'],flush=True)
 with log.open('w') as f:r=subprocess.run([sys.executable,str(PROJECT/'src/run_confirmation.py'),'--case',task['case'],'--panel',args.panel,'--selection',args.selection,'--folder',args.folder],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
 if r.returncode:print(log.read_text()[-4000:],flush=True);raise SystemExit(r.returncode)
 print('CASE_DONE confirmation',task['case'],flush=True)
