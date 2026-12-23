"""Shared guards and single-slot transport for both fixed and routed modes."""
from pathlib import Path
import contextlib,os,struct,time
from common import read,sha
from calibration import setup
from pack_live import HEADS,SIZES
from transport import server
from gentle import health
SLOTS=[*HEADS,'augmented','cycle']
def assets(root,cfg):
    if any(n.startswith('LIVE_K4_') or n.startswith('DYNASPEC_') for n in os.environ):
        raise ValueError('External routing flags')
    _,target,models=setup(root,cfg)
    path=root/'tmp/vocab-k4'/cfg['build_run']
    assert sha(path/'build.json')==cfg['build_sha256']
    info=read(path/'build.json')
    binary=root/'tmp/live-k4/build/bin/llama-server'
    for k,v in info['engine'].items():
        assert sha(binary.parent/k)==v, k
    for k,v in info['changes'].items():
        assert sha(Path(__file__).parent/k)==v, k
    bundle=path/'live.bin'
    assert sha(bundle)==info['bundle']['sha256']
    return binary,target,models,bundle

def fields(path):
    with path.open('rb') as f:
        return list(struct.iter_unpack('<9i',f.read()))

@contextlib.contextmanager
def serve(assets,mode,basename,audit=False):
    binary,target,models,bundle=assets
    env={'LLAMA_DSPARK_NATIVE_D2T':'0'}
    if mode.startswith('res-'):
        draft=models['stock']
        env.update(LIVE_K4_MODEL=str(bundle),LIVE_K4_MODE=str(SLOTS.index(mode[4:])),
                   LIVE_K4_LOG=str(basename.with_suffix('.events')))
        if audit:
            env.update(LIVE_K4_AUDIT=str(basename.with_suffix('.audit')))
    else:
        draft=models[mode]
    log=basename.with_suffix('.log')
    with server(binary,target,draft,log,trace=False,depth=4,
                extra_args=('--load-mode','none'),extra_env=env) as api:
        yield api
    report=log.read_text(errors='replace')
    if mode.startswith('res-'):
        marker='LIVE_K4 mode='+env['LIVE_K4_MODE']+' device='
        assert marker in report and ('Metal' in report.split(marker)[1][:20] or 'MTL' in report.split(marker)[1][:20])
        assert 'K=4 L=4 audit='+str(int(audit)) in report
    else:
        assert 'LIVE_K4 mode=' not in report

def check_events(r,events):
    tokens=r['tokens']
    offsets=[]
    if len(events)!=r['timings']['draft_cycles']:
        raise ValueError((r['id'],len(events),r['timings']))
    for rec in events:
        req,pos,h,n,anchor,*draft=rec
        p=pos-r['prompt_length']
        assert 0<=p<len(tokens) and tokens[p]==anchor, (r['id'],p,anchor)
        assert 0<=h<5 and SIZES[h]==n and len(draft)==4
        if offsets:
            k=offsets[-1]
            assert 0<=p-k-1<=4
            assert list(events[len(offsets)-1][5:5+p-k-1])==tokens[k+1:p], (r['id'],p,k)
        else:
            assert p==0
        offsets.append(p)
    return offsets
