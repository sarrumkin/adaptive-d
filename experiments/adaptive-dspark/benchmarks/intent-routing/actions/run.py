"""ORX entry point for every condition. The fixed environment is shared across conditions."""
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
workspace = Path((here / "workspace.txt").read_text().strip())
python = workspace / "tmp/intent-setfit-venv/bin/python"
if Path(sys.prefix) != python.parent.parent:
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="1", PYTHONHASHSEED="42")
    os.execve(python, [str(python), "-u", str(__file__)], env)
from classify import main

main()
