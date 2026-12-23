"""Read the preserved, SHA-checked ORX evidence without a running ORX server."""
from contextlib import contextmanager
import hashlib, json, tarfile
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
def metadata(name):
    record,=[r for r in json.loads((HERE/'runs.json').read_bytes()) if r['stage']==name]
    for key in ('log','snapshot','evidence'):
        with (HERE/record[key]).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==record[key+'_sha256']
    return record

class ReadTar:
    def __init__(self,src):
        self.src=src
    def raw(self,name):
        return self.src.extractfile(name).read()
    def json(self,name):
        return json.loads(self.raw(name))
    def jsonl(self,name):
        return list(map(json.loads,self.raw(name).splitlines()))

@contextmanager
def archive(name):
    record=metadata(name)
    assert record['answered'] and record['status']=='done'
    with tarfile.open(HERE/record['snapshot']) as code, tarfile.open(HERE/record['evidence']) as data:
        source=ReadTar(code)
        saved=ReadTar(data)
        meta=saved.json('metadata.json')
        assert record['commit']==meta['commit'] and record['run_id']==meta['run']
        assert meta['stage']==source.json('stage.json')==record['config']
        assert meta['threads']=='1' and meta['nice']==15
        yield source,saved,record
