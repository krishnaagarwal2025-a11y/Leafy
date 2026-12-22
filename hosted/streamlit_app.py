"""Public Community Cloud entry point. Never enable provider calls here."""

import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
runpy.run_path(str(root / "app.py"), init_globals={"PUBLIC_DEMO": True})
