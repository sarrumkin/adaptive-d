import json
import os
from pathlib import Path
import sys

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    root=Path((here/'workspace.txt').read_text().strip())
    py=root/'tmp/drafter-platform-mlx-env/bin/python'
    if Path(sys.prefix)!=py.parent.parent:os.execv(py,[str(py),str(__file__)])
    os.nice(12)
    os.environ.update(TOKENIZERS_PARALLELISM="false",OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    from train_vocab import fit
    out=root/'experiments/dspark-round-cost/lfm-llama-k3-training/data'/os.environ['ORX_RUN_ID']
    out.mkdir(parents=True,exist_ok=True)
    print('CONFIG LFM CPU train-only Gazeta output vocabularies, 70% editorial / 30% greedy, sizes 8192 and 16384',flush=True)
    def emit(phase,step,total):
        signal=dict(phase=phase,step=step)
        if total:signal['of']=total
        print('::orx:: '+json.dumps(signal),flush=True)
    fit(root,here,out,emit)
