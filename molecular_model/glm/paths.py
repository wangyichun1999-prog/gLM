"""Project root paths: ROOT / data and ROOT / res.

Defaults to the current directory; set GLM_ROOT to point at the directory holding data/ and res/
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("GLM_ROOT", "."))
DATA, RES = ROOT / "data", ROOT / "res"
