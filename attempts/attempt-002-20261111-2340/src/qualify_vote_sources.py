"""Download official candidate documentation only; no model scores are queried."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,urllib.request
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
DOCS=Path(__file__).resolve().parents[1]/"sources/data-docs";DOCS.mkdir(parents=True,exist_ok=True)
SOURCES=[("credit-default",350),("credit-approval",27),("online-shoppers",468),("indian-liver",225),("climate-crashes",252),("spectf-heart",96),("seizure-recognition",388),("chess-rook-depth",23),("poker-hand",158),("synthetic-control",139)]
def fetch(item):
 name,i=item;url=f"https://archive.ics.uci.edu/api/dataset?id={i}";dest=DOCS/f"uci-{name}-metadata.json"
 if not dest.exists():dest.write_bytes(urllib.request.urlopen(url,timeout=45).read())
 r=json.loads(dest.read_text());d=r.get("data",r)
 return {"dataset":name,"uci_id":i,"url":url,"metadata":str(dest.relative_to(ROOT)),"name":d.get("name"),"status":r.get("status"),"data_url":d.get("data_url")}
rows=list(ThreadPoolExecutor(max_workers=5).map(fetch,SOURCES))
(A/"evidence/vote-confirmation-qualification.json").write_text(json.dumps({"status":"candidate documentation downloaded; qualification/reading not yet complete; no model scores","sources":rows},indent=2)+"\n")
for r in rows:print(r)
