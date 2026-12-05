"""ORX entry point for every condition. The fixed environment is shared across conditions."""
import json
import os
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
workspace = Path((here / "workspace.txt").read_text().strip())
python = workspace / "tmp/intent-setfit-venv/bin/python"
if Path(sys.prefix) != python.parent.parent:
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="1", PYTHONHASHSEED="42")
    os.execve(python, [str(python), "-u", str(__file__)], env)

# Queue candidate processes without competing with headroom or the rules baseline.
# ORX writes exit.json after the baseline process terminates.
if (here/"mode.txt").read_text().strip() != "rules":
    baseline=Path.home()/".local/share/openresearch/local-runs/8368bbc5-ae8e-42f0-8513-4a479bfc5beb"
    print('::orx:: {"phase":"stand"}',flush=True)
    print("WAIT_BASELINE",baseline.name,flush=True)
    receipt=baseline/"exit.json"
    while not receipt.exists():
        time.sleep(20)
    if json.loads(receipt.read_bytes())["code"]!=0:
        raise RuntimeError(f"Rules baseline {baseline.name} requires repair")
    summary=baseline/"repo/evidence/summary.json"
    if not summary.is_file():
        raise RuntimeError(f"Missing measured rules baseline: {summary}")

from classify import main

main()
