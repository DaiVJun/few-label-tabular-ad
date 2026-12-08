"""Execute each frozen task in its own process; logs and errors remain in this attempt's artifacts."""
import argparse,json,subprocess,sys,time
from project_paths import ROOT,PROJECT,RUNS
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['initial','reference','fusion-controls','cross-teacher','conservative'],required=True);parser.add_argument('--shard',type=int,required=True);parser.add_argument('--shards',type=int,default=2);args=parser.parse_args()
 scripts={'initial':'run_standard.py','reference':'run_reference.py','fusion-controls':'run_fusion_controls.py','cross-teacher':'run_cross_teacher.py','conservative':'run_conservative.py'};config=json.loads((PROJECT/('configs/expanded-development-panel.json' if args.stage=='conservative' else 'configs/standard-panel.json')).read_text());failures=[]
 for task in config['tasks'][args.shard::args.shards]:
  folder={'initial':'initial','reference':'positive-reference','fusion-controls':'fusion-controls','cross-teacher':'cross-teacher','conservative':'conservative-development'}[args.stage]
  if (RUNS/folder/task['protocol']/task['dataset']/'receipt.json').exists():continue
  logs=RUNS/folder/'logs';logs.mkdir(parents=True,exist_ok=True);log=logs/(task['case']+'.log')
  cmd=[sys.executable,str(PROJECT/'src'/scripts[args.stage]),'--shard','0','--shards','1','--case',task['case']]
  if args.stage=='initial':cmd.extend(['--kind','initial'])
  start=time.monotonic();print('CASE_START',args.stage,task['case'],flush=True)
  try:
   with log.open('w') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
   code=r.returncode
  except subprocess.TimeoutExpired:code=124
  if code:
   failures.append({'task':task,'exit_code':code,'log':str(log.relative_to(ROOT))});print('CASE_FAILED',task['case'],code,log.read_text()[-2500:],flush=True)
  else:print('CASE_DONE',args.stage,task['case'],round(time.monotonic()-start,2),flush=True)
 if failures:
  (RUNS/folder/('failures-shard-'+str(args.shard)+'.json')).write_text(json.dumps(failures,indent=2)+'\n');raise SystemExit(1)
