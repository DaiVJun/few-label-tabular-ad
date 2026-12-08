"""Two ancillary queues for low-row tasks; same recipe, per-case file locks."""
import argparse,json,subprocess,sys
from project_paths import ROOT,PROJECT,RUNS
from support import dataset
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);args=p.parse_args();panel=json.loads((PROJECT/'configs/panel.json').read_text())
tasks=[t for t in panel['tasks'] if dataset(t['protocol'],t['dataset'])['context_rows']<2000];tasks.sort(key=lambda t:-dataset(t['protocol'],t['dataset'])['columns'])
logs=RUNS/'zeroa/logs';logs.mkdir(exist_ok=True)
for t in tasks[args.shard::2]:
 if (RUNS/'zeroa'/t['protocol']/t['dataset']/'receipt.json').exists():continue
 print('SMALL_CASE_START',t['case'],flush=True)
 with (logs/(t['case']+'.small.log')).open('a') as f:r=subprocess.run([sys.executable,'-u',str(PROJECT/'src/run_zeroa.py'),'--case',t['case']],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise SystemExit(r.returncode)
 print('SMALL_CASE_DONE',t['case'],flush=True)
