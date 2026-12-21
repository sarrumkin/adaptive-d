"""Copy just the depth artifacts, reusing the original read-only ORX evidence collector."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
PARENT = HERE.parent/"learned-policy"
sys.path.insert(0, str(PARENT/"src"))
import collect
from common import read, write


def archive(names):
    collect.HERE = HERE
    collect.DATA = HERE/"data"
    stages = ("baseline", "fit", "test")
    expected = ("depth_base", "depth_fit", "depth_test")
    files = (["base.json"], ["coefficients.json", "cal.npz", "direct_cal.npz"],
             ["summary.json", "test.npz", "direct_test.npz"])
    records = []
    for key, stage, nameset, run in zip(stages, expected, files, names, strict=True):
        info = collect.collect(key, run, answered=True)
        assert info["config"]["stage"] == stage
        for f in nameset:
            output = (HERE if f == "summary.json" else HERE/"data")/f
            collect.copy(collect.CACHE/run/f, output)
        records.append(info)
    write(HERE/"runs.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, metavar=("BASELINE", "FIT", "TEST"))
    args = parser.parse_args()
    archive(args.runs or [r["run_id"] for r in read(HERE/"runs.json")])
