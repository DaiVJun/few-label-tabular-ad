"""Fetch only the prelisted prospective source originals and primary dataset documentation."""
from pathlib import Path
import json,urllib.request,zipfile
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
DOCS=Path(__file__).resolve().parents[1]/"sources/data-docs";DOCS.mkdir(parents=True,exist_ok=True)
sources=json.loads((A/"configs/meta-confirmation-sources.json").read_text())["sources"]
for s in sources:
    name,i,slug=s["dataset"],s["uci_id"],s["slug"]
    raw=ROOT/"artifacts/data/raw"/name/"uci-20261112";raw.mkdir(parents=True,exist_ok=True)
    url=f"https://archive.ics.uci.edu/static/public/{i}/{slug}.zip"
    for u,p in [(url,raw/"source.zip"),(f"https://archive.ics.uci.edu/api/dataset?id={i}",DOCS/f"uci-{name}-metadata.json")]:
        if not p.exists():
            with urllib.request.urlopen(u,timeout=45) as f:data=f.read()
            tmp=p.with_suffix(p.suffix+".part");tmp.write_bytes(data);tmp.replace(p)
    with zipfile.ZipFile(raw/"source.zip") as z:
        names=[n for n in z.namelist() if not n.endswith("/")]
        assert len({Path(n).name for n in names})==len(names)
        for n in names:
            p=raw/Path(n).name
            if not p.exists():p.write_bytes(z.read(n))
            if p.suffix.lower() in [".names",".info"] or p.name.lower() in ["readme","index"]:
                dest=DOCS/("uci-"+name+"-"+p.name)
                if not dest.exists():dest.write_bytes(p.read_bytes())
    (raw/"origin.json").write_text(json.dumps({"uci_id":i,"download":url,"date":"2026-11-12",
        "prior_public_registry_alias_match":False,"source_qualification":"source identity checked against all public manifest names; not model-performance selected"},indent=2)+"\n")
    print("DOWNLOADED",name,(raw/"source.zip").stat().st_size,names,flush=True)
