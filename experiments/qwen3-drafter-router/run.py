"""Launch one isolated study stage on Apple Silicon. See README for the offline analysis."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    work = Path(sys.argv[1] if len(sys.argv) > 1 else (ROOT / "workspace.txt").read_text().strip()).resolve()
    config = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "stage.json").resolve()
    for key in ["VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.nice(10)
    exe = "/usr/bin/caffeinate"
    os.execv(exe, [exe, "-s", str(work / "env/bin/python"), "-u", str(ROOT / "src/stage.py"),
                   str(work), str(config)])
