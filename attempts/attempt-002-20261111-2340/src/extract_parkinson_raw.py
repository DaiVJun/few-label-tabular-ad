"""One-time raw RAR extraction: .tools/uv run --locked --with libarchive-c python <thisfile>."""
from pathlib import Path
import libarchive
ROOT=Path(__file__).resolve().parents[3];raw=ROOT/"artifacts/data/raw/parkinson-sound/uci-20261112"
with libarchive.file_reader(str(raw/"Parkinson_Multiple_Sound_Recording.rar")) as archive:
 for entry in archive:
  if entry.isfile:
   target=raw/Path(entry.pathname).name
   if not target.exists():target.write_bytes(b"".join(entry.get_blocks()))
