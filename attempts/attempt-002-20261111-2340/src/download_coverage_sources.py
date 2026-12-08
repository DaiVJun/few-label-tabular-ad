"""Fetch the fixed prospective source panel before any model scoring."""
from pathlib import Path
import io,json,urllib.request,zipfile
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
DOCS=Path(__file__).resolve().parents[1]/"sources/data-docs";DOCS.mkdir(parents=True,exist_ok=True)
cfg=json.loads((A/"configs/coverage-confirmation-sources.json").read_text())
for s in cfg["sources"]:
    name,i,slug=s["dataset"],s["uci_id"],s["slug"];raw=ROOT/"artifacts/data/raw"/name/"uci-20261112";raw.mkdir(parents=True,exist_ok=True)
    u=f"https://archive.ics.uci.edu/static/public/{i}/{slug}.zip"
    for url,path in [(u,raw/"source.zip"),(f"https://archive.ics.uci.edu/api/dataset?id={i}",DOCS/f"uci-{name}-metadata.json")]:
        if not path.exists():
            with urllib.request.urlopen(url,timeout=45) as f:data=f.read()
            temp=path.with_suffix(path.suffix+".part");temp.write_bytes(data);temp.replace(path)
    def unpack(blob):
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for n in z.namelist():
                if n.endswith("/"):continue
                p=Path(n)
                if p.suffix.lower()==".zip" and name=="bank-marketing":
                    if p.name=="bank.zip":unpack(z.read(n))
                    continue
                if p.suffix.lower() in [".jpg",".png",".cc"]:continue
                data=z.read(n);target=raw/p.name
                if not target.exists():target.write_bytes(data)
                doc=p.suffix.lower() in [".names",".info",".pdf"] or any(k in p.name.lower() for k in ["readme","description","names"])
                if doc and len(data)<=10000000:
                    out=DOCS/("uci-"+name+"-"+p.name)
                    if not out.exists():out.write_bytes(data)
    unpack((raw/"source.zip").read_bytes())
    (raw/"origin.json").write_text(json.dumps({"uci_id":i,"url":u,"date":"2026-11-12","qualification":"source absent from77source development; aliases checked before model scoring"},indent=2)+"\n")
    print("PROSPECTIVE_DOWNLOAD",name,(raw/"source.zip").stat().st_size,[p.name for p in raw.iterdir() if p.name!="source.zip"],flush=True)
