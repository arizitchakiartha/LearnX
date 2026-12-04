"""Record configuration, dataset fingerprint and software versions."""
from pathlib import Path
import hashlib, json, platform, sys
from importlib.metadata import version, PackageNotFoundError


def record_run(config,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256()
    with open(config["data_path"],"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): digest.update(block)
    packages={}
    for name in ["numpy","pandas","scipy","scikit-learn","statsmodels","torch","xgboost","lightgbm","catboost"]:
        try: packages[name]=version(name)
        except PackageNotFoundError: pass
    info={"config":config,"data_sha256":digest.hexdigest(),"python":sys.version,"platform":platform.platform(),"packages":packages}
    (out/"run_metadata.json").write_text(json.dumps(info,indent=2)); return info
