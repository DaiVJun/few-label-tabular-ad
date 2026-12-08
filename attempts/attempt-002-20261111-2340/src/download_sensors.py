"""Download primary UCI sensor originals; no model scores or target fitting."""
from pathlib import Path
import json,urllib.request,zipfile

ROOT=Path(__file__).resolve().parents[3]
DOCS=Path(__file__).resolve().parents[1]/"sources/data-docs";DOCS.mkdir(parents=True,exist_ok=True)
SOURCES=[("wilt",285,"wilt"),("ozone-eight-hour",172,"ozone+level+detection"),("ionosphere",52,"ionosphere")]
def fetch(url,path):
    if path.exists():return
    with urllib.request.urlopen(url,timeout=30) as response:data=response.read()
    temp=path.with_suffix(path.suffix+".part");temp.write_bytes(data);temp.replace(path)

for name,source_id,slug in SOURCES:
    raw=ROOT/"artifacts/data/raw"/name/"uci-20261112";raw.mkdir(parents=True,exist_ok=True)
    url=f"https://archive.ics.uci.edu/static/public/{source_id}/{slug}.zip";fetch(url,raw/"source.zip")
    with zipfile.ZipFile(raw/"source.zip") as archive:
        names=[n for n in archive.namelist() if not n.endswith("/")]
        assert len({Path(n).name for n in names})==len(names)
        for n in names:
            target=raw/Path(n).name
            if not target.exists():target.write_bytes(archive.read(n))
            if target.suffix.lower() in [".names",".txt"]:
                ref=DOCS/("uci-"+name+"-"+target.name)
                if not ref.exists():ref.write_bytes(target.read_bytes())
    meta=f"https://archive.ics.uci.edu/api/dataset?id={source_id}"
    fetch(meta,DOCS/("uci-"+name+"-metadata.json"))
    (raw/"origin.json").write_text(json.dumps({"uci_id":source_id,"download":url,"metadata":meta,
        "date":"2026-11-12","project_new_source":True,"observed_old_source_search":"no match in public registry, source lists, raw names, metadata or zip members"},indent=2)+"\n")
    print("DOWNLOADED",name,(raw/"source.zip").stat().st_size,names,flush=True)
