"""Generate a deterministic crossover schedule before any candidate sees these prompts."""
from pathlib import Path
from common import read, write, sha
from reference import DEV
from pack_live import HEADS
import argparse

PILOT=['ar','stock','fr32','res-fr32','res-augmented']
CAL=PILOT+['gazeta','python','spanish','res-stock','res-gazeta','res-python','res-spanish']
assert set(CAL)=={'ar',*HEADS,*('res-'+h for h in HEADS),'res-augmented'}

def pilot():
    return [dict(block=0,panel='dev',cap=96,items=[
        dict(prompt=prompt,id=name,cell=name,legacy=name=='open') for name,prompt,key in DEV])]

def choose(summary):
    def winner(panel,variants):
        assert len(variants)==5
        return max(variants,key=lambda v:summary[panel][v]['tps'])
    return {p:dict(native=winner(p,HEADS),fixed=winner(p,['res-'+h for h in HEADS]))
            for p in summary}

def order(phase,panels,selected=None):
    if phase=='pilot':
        return [dict(mode=m,slot=j,repetition=0,block=0,panels=['dev']) for j,m in enumerate(PILOT)]
    if phase=='cal':
        modes={p:CAL for p in panels}
    else:
        assert phase=='test'
        modes={p:list(dict.fromkeys(['ar','stock','fr32',selected[p]['native'],selected[p]['fixed'],'res-augmented']))
               for p in panels}
    cells=[]
    for b in range(6 if phase=='cal' else 12):
        # If several secondary panels are co-scheduled, share a server for like modes.
        all_modes=list(dict.fromkeys(m for p in panels for m in modes[p]))
        shift=b%len(all_modes)
        rotated=all_modes[shift:]+all_modes[:shift]
        for j,sequence in enumerate((rotated,list(reversed(rotated)))):
            for slot,mode in enumerate(sequence):
                active=[p for p in panels if mode in modes[p]]
                cells.append(dict(mode=mode,block=b,repetition=j,slot=slot,panels=active))
    return cells

def lock(directory,phase,panels,calibration=None):
    config=read(directory/'stage.json')
    for key in ('cap','completed','selection','calibration','calibration_sha256'):
        config.pop(key,None)
    if phase=='pilot':
        write(directory/'pilot.json',pilot())
    else:
        assert sha(directory/(phase+'.json'))==read(directory/'fresh.json')['queues'][phase]
    if phase=='test':
        assert calibration
        config.update(calibration=calibration.parent.name,calibration_sha256=sha(calibration),
                      selection=choose(read(calibration)))
    sequence=order(phase,panels,config.get('selection'))
    write(directory/'order.json',sequence)
    inputs=directory/(phase+'.json')
    counts={(q['panel'],q['block']):len(q['items']) for q in read(inputs)}
    n=sum(counts[p,c['block']] for c in sequence for p in c['panels'])
    config.update(stage='measure',phase=phase,panels=panels,requests=n,inputs=inputs.name,
                  inputs_sha256=sha(inputs),order_sha256=sha(directory/'order.json'))
    write(directory/'stage.json',config)
    print(phase,panels,n,'requests in',len(sequence),'cells',config.get('selection',{}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['pilot','cal','test'])
    parser.add_argument('panels',nargs='+')
    parser.add_argument('--calibration',type=Path)
    a=parser.parse_args()
    lock(Path(__file__).parent,a.phase,a.panels,a.calibration)
