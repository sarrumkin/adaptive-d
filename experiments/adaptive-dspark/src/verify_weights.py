"""Verify every backbone tensor in all native experts and the packed rows used by the switcher."""
from pathlib import Path
import hashlib
import json
import sys
import struct
import gzip

DATA = Path(__file__).resolve().parents[1] / "benchmarks"
STUDY=DATA.parents[1]/"drafter-pruning"
sys.path.insert(0,str(STUDY/"model"))
from shortlist import GGUF

def tensor_hash(model,key):
    t=model.by_name[key]
    with model.path.open("rb") as f:
        f.seek(model.data_start+t["offset"])
        return hashlib.sha256(f.read(t["length"])).hexdigest()

def verify():
    stock=GGUF(STUDY/"local-assets/models/LFM2.5-2.6B-DSpark-Q8_0.gguf")
    directory=DATA.parents[2]/"tmp/resident-head-input/heads"
    unchanged=sorted(set(stock.by_name)-{"markov_w2.weight"})
    hashes={k:tensor_hash(stock,k) for k in unchanged}
    ids=json.loads(gzip.decompress((DATA/"data/head-ids.json.gz").read_bytes()))
    for i,head in enumerate(("mix","en","ru")):
        m=GGUF(directory/(head+".gguf"));assert set(m.by_name)==set(stock.by_name)|{"output.weight","d2t"}
        for k in unchanged:
            assert stock.by_name[k]["dims"]==m.by_name[k]["dims"] and stock.by_name[k]["kind"]==m.by_name[k]["kind"]
            assert hashes[k]==tensor_hash(m,k), (head,k)
        with (directory/f"{i}.bin").open("rb") as packed:
            for k in ("markov_w2.weight","output.weight","d2t"):
                blob=packed.read(m.by_name[k]["length"])
                assert hashlib.sha256(blob).hexdigest()==tensor_hash(m,k)
                if k=="d2t":assert list(struct.unpack("<8192i",blob))==ids[head]
            assert not packed.read(1)
    return dict(unchanged_tensors=len(hashes),unchanged_bytes=sum(stock.by_name[k]["length"] for k in hashes),
                checked_heads=["mix","en","ru"],packed_order=["markov_w2.weight","output.weight","d2t"],stock_tensor_sha256=hashes)

if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
