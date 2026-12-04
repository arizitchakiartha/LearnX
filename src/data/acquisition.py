"""Download a public CSV/JSON resource with a recorded source and checksum."""
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlparse
import hashlib, json


def download_public_data(url,destination,max_bytes=50_000_000):
    if urlparse(url).scheme != "https": raise ValueError("Use an HTTPS public source")
    destination=Path(destination); destination.parent.mkdir(parents=True,exist_ok=True)
    with urlopen(url,timeout=30) as response:
        content=response.read(max_bytes+1)
    if len(content)>max_bytes: raise ValueError("Resource exceeds configured size")
    destination.write_bytes(content)
    info={"source":url,"sha256":hashlib.sha256(content).hexdigest(),"bytes":len(content)}
    destination.with_suffix(destination.suffix+".metadata.json").write_text(json.dumps(info,indent=2))
    return info
