"""Fetch official raw sources/docs for a prelisted future panel; no prediction imports."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,urllib.request,zipfile
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
DOCS=Path(__file__).resolve().parents[1]/"sources/data-docs";DOCS.mkdir(parents=True,exist_ok=True)
names=["credit-default","credit-approval","online-shoppers","indian-liver","climate-crashes","spectf-heart","secom","chess-rook-depth","poker-hand","synthetic-control"]
def one(name):
 meta=DOCS/f"uci-{name}-metadata.json";d=json.loads(meta.read_text())["data"];i=d["uci_id"]
 slug=d["repository_url"].rsplit("/",1)[1];url=f"https://archive.ics.uci.edu/static/public/{i}/{slug}.zip"
 dest=ROOT/"artifacts/data/raw"/name/"uci-20261112";dest.mkdir(parents=True,exist_ok=True)
 p=dest/"source.zip"
 if not p.exists():p.write_bytes(urllib.request.urlopen(url,timeout=55).read())
 files=[]
 with zipfile.ZipFile(p) as z:
  for f in z.infolist():
   if f.is_dir() or f.filename.lower().endswith((".jpg",".jpeg",".png",".pdf",".xls",".xlsx")):continue
   target=dest/Path(f.filename).name
   if not target.exists():target.write_bytes(z.read(f))
   files.append(target.name)
   if target.suffix in [".names",".info",".html"] or target.name=="DonorNote.txt":
    out=DOCS/f"uci-{name}-{target.name}"
    if not out.exists():out.write_bytes(target.read_bytes())
 if name=="credit-default":
  p=dest/"official-data.csv"
  if not p.exists():p.write_bytes(urllib.request.urlopen(d["data_url"],timeout=40).read())
  files.append(p.name)
 return {"dataset":name,"uci_id":i,"url":url,"raw":str(dest.relative_to(ROOT)),"files":files,"bytes_zip":(dest/"source.zip").stat().st_size}
rows=list(ThreadPoolExecutor(max_workers=5).map(one,names))
(A/"evidence/vote-confirmation-downloads.json").write_text(json.dumps({"sources":rows,"excluded_before_model_scoring":{"seizure-recognition":"official API404 and page403; original documentation not qualified","parkinsons":"raw32recording prefixes/24PD vs official31people/23PD; person mapping unresolved, excluded before any model scoring; replaced by documented industrialSECOM"}},indent=2)+"\n")
for r in rows:print(r)
