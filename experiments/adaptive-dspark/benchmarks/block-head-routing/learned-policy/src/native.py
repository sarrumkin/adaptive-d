import os, shutil, subprocess, time
from pathlib import Path
from common import read, sha

def inputs(root,cfg,split):
    path=root/'tmp/vocab-k4'/cfg['archive']/(split+'.json')
    assert sha(path)==cfg['queues'][split]
    return [dict(**r,block=q['block'],panel=q['panel'],cap=q['cap']) for q in read(path) for r in q['items']]

def check_assets(root,cfg,bin_name='dynaspec-build'):
    assets=root/'experiments/drafter-pruning/local-assets/models'
    target=assets/'LFM2.5-2.6B-Q8_0.gguf'
    stock=assets/'LFM2.5-2.6B-DSpark-Q8_0.gguf'
    binary=root/'tmp'/bin_name/'bin/llama-server'
    for k,v in cfg['engine'].items():
        if sha(binary.parent/k)!=v: raise ValueError(k)
    if sha(target)!='36587fdf27bdfc69caf2637273679a0870ec155162161bde6fd16e8c70bdb757': raise ValueError(target)
    if sha(stock)!='85a98fafdaf1328b6876fd1360d7ed69e74c6cefc14dd07fb6306e1940386c87': raise ValueError(stock)
    if any(n.startswith('DYNASPEC_') for n in os.environ): raise ValueError('External overrides')
    return binary,target,stock

def guard(out):
    free=shutil.disk_usage(out).free/2**30
    pressure=int(subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level']))
    if free < 3 or pressure >= 4:
        raise RuntimeError(f'Release model: disk {free:.1f} GiB pressure {pressure}')
    thermal=subprocess.check_output(['/usr/bin/pmset','-g','therm'],text=True)
    if pressure>1 or 'CPU_Speed_Limit = ' in thermal and 'CPU_Speed_Limit = 100' not in thermal:
        print('COOLING',pressure,thermal)
        time.sleep(20)
    return free,pressure

def tokenize(api,text):
    rendered=api('apply-template',dict(messages=[dict(role='user',content=text)],chat_template_kwargs={'enable_thinking':False}))['prompt']
    return api('tokenize',dict(content=rendered,add_special=False,parse_special=True))['tokens']

def rest(t,fraction):
    active=time.monotonic()-t
    time.sleep(active*(1/fraction-1))
    return active,time.monotonic()-t-active
