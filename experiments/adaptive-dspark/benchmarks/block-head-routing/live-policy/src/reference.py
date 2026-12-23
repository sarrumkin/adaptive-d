"""Native proposal references only. The DYNASPEC_TRACE path is excluded from TPS comparisons."""
import json, struct, time
from calibration import setup, WARM
from common import emit, sha, write
from controls import native_acceptance
from gentle import guard, pace
from native import tokenize
from transport import generate, server

DEV=[
    ("number","Return only a number.\n\nThere are 6 rows of 7 chairs each. Five chairs are empty. How many are occupied?", "37"),
    ("name","Назови только имя.\n\nЗоя пришла раньше Антона. Антон пришёл раньше Ирины. Кто пришёл первым?", "Зоя"),
    ("spanish","Translate into Spanish. Give only the translation.\n\nThe library opens on Monday at eight in the morning.", "lunes"),
    ("python","Give only a Python code block defining a function called add_four(n) that returns n plus four.", "add_four"),
    ("mixed","Напиши одно предложение о сумме квадратов. Затем дай функцию sum_sq(xs) на Python в блоке кода и один пример.", "sum_sq"),
    ("open","Explain why the Moon has phases in two sentences.", None),
]
def render(api, prompt, legacy=False):
    base=tokenize(api,prompt)
    assert base[0]==124899 and base[-1]==124901 and 124894 not in base
    return base if legacy else [124894]+base+[124902,8]

def read_trace(path,offset):
    with path.open('rb') as f:
        assert struct.unpack('<8sII',f.read(16))==(b'DYTRACE1',2048,1)
        f.seek(offset)
        b=f.read()
    rows=list(struct.iter_unpack('<III8192x',b))
    assert len(rows)%4==0
    chains=[]
    for j in range(0,len(rows),4):
        r=rows[j:j+4]
        assert [x[0] for x in r]==list(range(4))
        ids=[r[0][1]]+[x[2] for x in r]
        assert ids[:-1]==[x[1] for x in r]
        chains.append(ids)
    return chains

def run(root,out,cfg):
    total=len(DEV)*len(cfg['modes'])
    emit('native',0,total,'requests')
    binary,target,models=setup(root,cfg)
    ar={}
    nr=nchains=diff=0
    with (out/'reference.jsonl').open('x',buffering=1) as stream:
        for mode,draft in models.items():
            state=guard(out)
            t=time.monotonic()
            log=out/(mode+'.log')
            trace=out/(mode+'.trace')
            env={"LLAMA_DSPARK_NATIVE_D2T":"0"}
            if draft:
                env.update(DYNASPEC_TRACE=str(trace),DYNASPEC_TOPL="1")
            with server(binary,target,draft,log,trace=True,depth=4,
                        extra_args=('--load-mode','none'),extra_env=env) as api:
                generate(api,render(api,WARM),24)
                pace(t,cfg['active_fraction'])
                for i,(name,prompt,key) in enumerate(DEV):
                    state=guard(out)
                    t=time.monotonic()
                    ids=render(api,prompt,name=='open')
                    start=trace.stat().st_size if draft else 0
                    a=generate(api,ids,cfg['cap'])
                    chains=read_trace(trace,start) if draft else []
                    if draft:
                        assert len(chains)==a["timings"]["draft_cycles"]
                        assert ids==ar[name]["ids"]
                        diff+=int(any(a[k]!=ar[name][k] for k in ('tokens','native_stop')))
                    else:
                        ar[name]=dict(ids=ids,**a)
                    row=dict(mode=mode,id=name,prompt=prompt,ids=ids,chains=chains,health=state,
                             contains_key=None if key is None else key.lower() in a['text'].lower(),**a)
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                    print('DEV',mode,name,len(a['tokens']),len(chains),repr(a['text'][:150]))
                    nr+=1
                    nchains+=len(chains)
                    emit('native',nr,total,'requests',chains=nchains,diffs=diff)
                    pace(t,cfg['active_fraction'])
    result=dict(requests=nr,blocks=nchains,pairs=nr-len(DEV),diffs=diff,
                sha256=sha(out/'reference.jsonl'))
    assert nr==total and nchains>0
    write(out/'reference-summary.json',result)
    print("FINAL reference",json.dumps(result))
