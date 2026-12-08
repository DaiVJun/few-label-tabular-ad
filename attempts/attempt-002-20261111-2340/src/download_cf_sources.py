"""Download primary documents/raw inputs before model evaluation; qualification is label-definition based."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,urllib.request,zipfile
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
DOCS=Path(__file__).resolve().parents[1]/"sources/data-docs";DOCS.mkdir(parents=True,exist_ok=True)
cfg=json.loads((A/"configs/continuous-confirmation-sources.json").read_text())
docs=DOCS/"continuous-confirmation-docs";docs.mkdir(parents=True,exist_ok=True)
def get(url,path):
 if path.exists():return
 for attempt in range(3):
  try:
   req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0 research data qualification"})
   with urllib.request.urlopen(req,timeout=45) as r:data=r.read()
   path.write_bytes(data);return
  except Exception:
   if attempt==2:raise
def one(s):
 n,i=s["dataset"],s["uci_id"];raw=ROOT/"artifacts/data/raw"/n/"uci-20261112";raw.mkdir(parents=True,exist_ok=True)
 meta=docs/(n+"-metadata.json");get("https://archive.ics.uci.edu/api/dataset?id="+str(i),meta)
 m=json.loads(meta.read_text());assert m["status"]==200,m
 get("https://archive.ics.uci.edu/static/public/"+str(i)+"/"+m["data"]["repository_url"].rsplit("/",1)[1]+".zip",raw/"source.zip")
 with zipfile.ZipFile(raw/"source.zip") as z:
  for f in z.infolist():
   dest=raw/f.filename
   assert dest.resolve().is_relative_to(raw.resolve())
  z.extractall(raw)
 for f in raw.rglob("*"):
  if f.is_file() and f.suffix.lower() in [".names",".info",".txt",".html"] and f.stat().st_size<100000:
   if f.name.lower() not in ["ticdata2000.txt","ticeval2000.txt","tictgts2000.txt","train_data.txt","test_data.txt"]:
    (docs/(n+"-"+f.name.lower().replace("_","-").replace(" ","-"))).write_bytes(f.read_bytes())
 if m["data"].get("data_url"):get(m["data"]["data_url"],raw/"official-data.csv")
 print(n,{"metadata":m["data"].get("name"),"files":[str(p.relative_to(raw)) for p in raw.rglob("*") if p.is_file()],"additional":m["data"].get("additional_info")},flush=True)
 return {"dataset":n,"uci_id":i,"metadata":str(meta.relative_to(ROOT)),"raw":str(raw.relative_to(ROOT)),"evaluation_read":False}
with ThreadPoolExecutor(max_workers=4) as ex:results=list(ex.map(one,cfg["sources"]))
(A/"evidence/continuous-confirmation-downloads.json").write_text(json.dumps(results,indent=2)+"\n")
