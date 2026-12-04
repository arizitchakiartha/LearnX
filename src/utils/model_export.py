"""Save and load complete preprocessing/model pipelines."""
from pathlib import Path
import joblib


def save_model(model,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); joblib.dump(model,path)


def load_model(path):
    # Only load trusted files: joblib deserialization can execute code.
    return joblib.load(path)
