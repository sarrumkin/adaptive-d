"""Build the grading image from the two immutable Git snapshots in sources.json."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("bigcodebench",type=Path)
    parser.add_argument("polymath",type=Path)
    parser.add_argument("--tag",default="dspark-quality:41205")
    args=parser.parse_args()
    revisions=json.loads((HERE.parent/"sources.json").read_bytes())["evaluators"]
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        for directory,name,upstream,paths in ((args.bigcodebench,"bigcodebench","BigCodeBench",["bigcodebench"]),
                                              (args.polymath,"polymath","PolyMath",["eval","requirements.txt"])):
            rev=revisions[upstream]["revision"]
            archive=subprocess.check_output(["git","-C",str(directory),"archive",rev,*paths])
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(root/name,filter="data")
        for file in ("worker.py","requirements-code.txt","requirements-math.txt","Dockerfile"):
            (root/file).write_bytes((HERE/file).read_bytes())
        subprocess.run(["docker","build","--platform","linux/arm64","-t",args.tag,str(root)],check=True)


if __name__=="__main__":
    main()
