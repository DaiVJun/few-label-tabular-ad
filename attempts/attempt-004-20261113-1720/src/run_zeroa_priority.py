"""Metadata-only longest-first scheduling; task scores remain separately locked."""
import argparse,fcntl,json,subprocess,sys,time
from pathlib import Path
from project_paths import ROOT,PROJECT,RUNS
from support import dataset
p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,default=0);args=p.parse_args()
while args.wait_pid:
 try:state=Path('/proc',str(args.wait_pid),'stat').read_text().split()[2]
 except FileNotFoundError:break
 if state=='Z':break
 time.sleep(2)
tasks=json.loads((PROJECT/'configs/panel.json').read_text())['tasks']
tasks.sort(key=lambda t:dataset(t['protocol'],t['dataset'])['columns']*(1+dataset(t['protocol'],t['dataset'])['context_rows']/7000),reverse=True)
logs=RUNS/'zeroa/logs';logs.mkdir(exist_ok=True)
for task in tasks:
 out=RUNS/'zeroa'/task['protocol']/task['dataset'];out.mkdir(parents=True,exist_ok=True)
 if (out/'receipt.json').exists():continue
 with (out/'dispatch.lock').open('a') as claim:
  try:fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:continue
  with (out/'run.lock').open('a') as probe:
   try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
  if (out/'receipt.json').exists():continue
  print('PRIORITY_CASE_START',task['case'],flush=True);log=logs/(task['case']+'.priority.log')
  with log.open('a') as f:r=subprocess.run([sys.executable,'-u',str(PROJECT/'src/run_zeroa.py'),'--case',task['case']],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  if r.returncode:print(log.read_text(errors='replace')[-6000:],flush=True);raise SystemExit(r.returncode)
  print('PRIORITY_CASE_DONE',task['case'],flush=True)
