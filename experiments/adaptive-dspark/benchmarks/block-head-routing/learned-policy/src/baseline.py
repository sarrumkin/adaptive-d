"""Pin previous study, reproduce prior learned control, and verify disjoint queues."""
import json, subprocess, sys, time
from pathlib import Path
from common import STUDY, read, write, sha, emit

def run(root, out, cfg):
    study=root/STUDY
    old=study.parent/'lfm-pilot'
    for name,value in read(Path('inputs.json')).items():
        if sha(root/name)!=value: raise ValueError(name)
    emit('baseline',0,1,'replays')
    start=time.monotonic()
    with (out/'replay.json').open('wb') as f:
        subprocess.run([sys.executable,old/'pilot.py'],stdout=f,check=True)
    stats=read(out/'replay.json')
    match=stats==read(old/'summary.json')
    test=stats['routing']['lower']
    print('Archive, stock/FR32/Spanish8, 48 development prompts, fixed stock anchors, offline only',
          json.dumps(dict(match=match,lower=test,counts=stats['splits'])))
    if not match: raise ValueError('replay != reference')
    emit('baseline',1,1,'replays',ratio=test['learned']['ratio'],oracle=test['oracle']['ratio'])
    time.sleep(2*(time.monotonic()-start))
    emit('queues',0,1,'manifests')
    sys.path.insert(0,str(study))
    import panel
    queues=panel.build(root/'tmp/dynaspec-training/train_sft.parquet')
    assert panel.manifest(queues)==read(study/'queues.json')
    for split in ('train','cal','test','diagnostic'):
        write(out/(split+'.json'),[q for q in queues if q['split']==split])
    summary=dict(match=match, ratio=test['learned']['ratio'], oracle=test['oracle']['ratio'],
                 splits=panel.manifest(queues)['counts'],sha256={p:sha(out/(p+'.json')) for p in ('train','cal','test','diagnostic')})
    write(out/'summary.json',summary)
    print('FINAL baseline',json.dumps(summary))
    emit('queues',1,1,'manifests',prompts=len({r['id'] for q in queues for r in q['items']}))
