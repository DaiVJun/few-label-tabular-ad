import argparse,json,subprocess,sys
from project_paths import ROOT,PROJECT,RUNS
parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);args=parser.parse_args();cfg=json.loads((PROJECT/'configs/panel.json').read_text());logs=RUNS/'zeroa/logs';logs.mkdir(parents=True,exist_ok=True)
for task in cfg['tasks'][args.shard::2]:
 if (RUNS/'zeroa'/task['protocol']/task['dataset']/'receipt.json').exists():continue
 print('CASE_START',task['case'],flush=True);log=logs/(task['case']+'.log')
 with log.open('a',encoding='utf-8') as f:r=subprocess.run([sys.executable,'-u',str(PROJECT/'src/run_zeroa.py'),'--case',task['case']],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:print(log.read_text(encoding='utf-8')[-5500:],flush=True);raise SystemExit(r.returncode)
 print('CASE_DONE',task['case'],flush=True)
