"""Save new UCI originals and metadata; not a model or evaluation entry point."""
from pathlib import Path
import json
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[3]
DOCS = Path(__file__).resolve().parents[1] / "sources/data-docs"
DOCS.mkdir(parents=True, exist_ok=True)
SOURCES=[("aps-scania",421,"aps+failure+at+scania+trucks"),("seismic-bumps",266,"seismic+bumps")]


def fetch(url,path):
    if path.exists(): return
    temporary=path.with_suffix(path.suffix+".part")
    with urllib.request.urlopen(url,timeout=60) as response,temporary.open("wb") as stream:
        while True:
            block=response.read(1024*1024)
            if not block: break
            stream.write(block)
    temporary.replace(path)


for name,source_id,slug in SOURCES:
    raw=ROOT/"artifacts/data/raw"/name/"uci-20261112"
    raw.mkdir(parents=True,exist_ok=True)
    url=f"https://archive.ics.uci.edu/static/public/{source_id}/{slug}.zip"
    fetch(url,raw/"source.zip")
    print(name,"downloaded",(raw/"source.zip").stat().st_size,flush=True)
    with zipfile.ZipFile(raw/"source.zip") as archive:
        for item in archive.namelist():
            if item.endswith("/"):continue
            target=raw/Path(item).name
            if not target.exists():target.write_bytes(archive.read(item))
            if target.suffix in [".txt",".names"]:
                copy=DOCS/("uci-"+name+"-"+target.name)
                if not copy.exists():copy.write_bytes(target.read_bytes())
        print(archive.namelist(),flush=True)
    metadata_url=f"https://archive.ics.uci.edu/api/dataset?id={source_id}"
    fetch(metadata_url,DOCS/("uci-"+name+"-metadata.json"))
    (raw/"origin.json").write_text(json.dumps({"source":name,"uci_id":source_id,"download":url,
        "metadata":metadata_url,"retrieval_date":"2026-11-12","project_new_source":True},indent=2)+"\n")
