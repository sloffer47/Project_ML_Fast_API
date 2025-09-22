"""IO helpers for model artifacts and simple versioning."""
from pathlib import Path
import joblib
import json

def save_model(obj, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, p)
    return str(p)

def save_metadata(d: dict, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w') as f:
        json.dump(d, f, indent=2)
    return str(p)
