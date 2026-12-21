"""One fixed local ORX entry point with low priority and a small thread pool."""
import json, os, sys
from pathlib import Path
src = Path(__file__).resolve().parent
root = Path((src/'workspace.txt').read_text().strip())
exe = root/'tmp/drafter-platform-mlx-env/bin/python'
if Path(sys.prefix) != exe.parent.parent:
    os.nice(15)
    for k in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[k] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['PYTHONUNBUFFERED'] = '1'
    os.execv('/usr/bin/caffeinate', ['caffeinate','-i',str(exe),str(src/'run.py')])
import importlib
cfg = json.loads((src/'stage.json').read_text())
out = root/'tmp/vocab-k4'/os.environ['ORX_RUN_ID']
out.mkdir(parents=True,exist_ok=True)
from common import write
meta = dict(run=out.name, experiment=os.getenv('ORX_EXPERIMENT'), commit=os.environ['ORX_COMMIT'],
            stage=cfg, python=sys.version, nice=os.getpriority(os.PRIO_PROCESS,0),
            threads=os.environ['VECLIB_MAXIMUM_THREADS'])
write(out/'metadata.json',meta)
print("LFM vocabulary K4",json.dumps(meta))
importlib.import_module(cfg['stage']).run(root,out,cfg)
