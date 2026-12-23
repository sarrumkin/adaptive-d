import hashlib, json
from pathlib import Path
STUDY = Path('experiments/adaptive-dspark/benchmarks/block-head-routing/learned-policy')
def write(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def read(path):
    return json.loads(path.read_bytes())
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def emit(phase, step, total, unit, **metrics):
    print('::orx:: '+json.dumps(dict(phase=phase,step=step,of=total,unit=unit,m=metrics),allow_nan=False),flush=True)
