"""Check the evidence offline, retrain from the panel, or repeat the live benchmark on a Mac."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import time_ns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(lhs, rhs):
    if isinstance(lhs, dict):
        return isinstance(rhs, dict) and lhs.keys() == rhs.keys() and all(close(lhs[k], rhs[k]) for k in lhs)
    if isinstance(lhs, list):
        return isinstance(rhs, list) and len(lhs) == len(rhs) and all(close(a, b) for a, b in zip(lhs, rhs))
    if isinstance(lhs, float):
        return abs(lhs-rhs) <= 1e-8 * max(1, abs(lhs))
    return lhs == rhs


def check():
    import csv
    import runpy
    from audit import run, load_processes, events_for
    from evidence import rows_for
    from analyze import one_summary, tables
    from diagnostics import details, grid
    from quality import check_stored
    from replication import aggregate
    from explorer import panels, write
    run()
    modes = read(DATA / "test/stage.json")["modes"]
    result = one_summary(rows_for("test"), modes, events_for("test"), load_processes("test"))
    replica = aggregate(rows_for("replication"), modes, events_for("replication"), load_processes("replication"))
    if not close(details(), read(ROOT / "analysis/diagnostics.json")):
        raise RuntimeError("The training or calibration diagnostics do not match")
    from slowdown import summarize as cost_breakdown
    if not close(cost_breakdown(), read(ROOT / "diagnosis/summary.json")):
        raise RuntimeError("The round costs, time differences or vocabulary coverage differ")
    print("Verified stock drafter diagnostics on both panels")
    from probe import discrepancies
    if not close(discrepancies(), read(ROOT / "analysis/probe.json")):
        raise RuntimeError("The restored top token comparisons do not match")
    if not close(discrepancies(extended=True), read(ROOT / "analysis/probe-extended.json")):
        raise RuntimeError("The repeated verification of divergent cases does not match")
    from target_replay import summarize
    if not close(summarize(), read(ROOT / "analysis/target.json")):
        raise RuntimeError("Target-only score vectors disagree with the reported maxima")

    def values(path):
        with path.open() as stream:
            return [[float(v) if numeric(v) else v for v in row]
                    for row in csv.reader(stream, delimiter="\t")]
    with tempfile.TemporaryDirectory() as tmp:
        grid(Path(tmp) / "calibration.tsv")
        for split, totals in (("test", result), ("replication", replica)):
            tail = "" if split == "test" else split
            directory = ROOT / "analysis" / tail
            if not close(totals, read(directory / "summary.json")):
                raise RuntimeError(f"The recalculated statistics differ for {split}")
            if not close(check_stored(split), read(directory / "quality.json")["first_pass"]):
                raise RuntimeError(f"The bundled per-answer scores differ for {split}")
            tables(Path(tmp) / tail, totals)
            for f in (Path(tmp) / tail).glob("*.tsv"):
                if not close(values(f), values(directory / f.name)):
                    raise RuntimeError(f"Different table for {split} in {f.name}")
            print(f"{split} verified. Pooled decode TPS")
            for mode, r in totals["methods"].items():
                print(f"{mode:16} {r['tps']:7.3f}   ID differences {r['token_mismatches']}/{r['n']}, "
                      f"stop differences {r['stop_mismatches']}/{r['n']}")
            pair = totals["comparison"][totals["primary"]["control"]]
            lo, hi = pair["ci95_pct"]
            print(f"Router vs fixed {pair['effect_pct']:+.3f}% (95% interval {lo:+.3f}% to {hi:+.3f}%)")
        viewer = Path(tmp) / "explorer.html"
        write(panels(), viewer)
        if digest(viewer) != digest(ROOT / "explorer.html"):
            raise RuntimeError("The packaged browser view does not match the evidence")
        print("Verified both panels in explorer.html")
        compose = runpy.run_path(str(ROOT / "paper/tables.py"))["compose"]
        if compose() != (ROOT / "paper/measurements.tex").read_text(encoding="utf-8"):
            raise RuntimeError("The LaTeX tables differ from the measurements")
        print("Verified the article tables for both panels and the target-only replay")
        article = ROOT / "article"
        render = runpy.run_path(str(article / "measure.py"))["compose"]
        if render() != (article / "measurements.tex").read_text(encoding="utf-8"):
            raise RuntimeError("The short report differs from the verified measurements")
        print("Verified the short report tables, comparisons and plot for both panels")


def numeric(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def fit(destination):
    from learn import train
    training = DATA / "train/train.npz"
    prices = read(DATA / "cal/selection.json")["cost_s"]
    assert digest(training) == read(DATA / "train/reference.json")["training_sha256"]
    result = train(training, prices, destination)
    expected = read(DATA / "validation/fits.json")["weights_sha256"]
    if result["weights_sha256"] != expected:
        print("Weights differ from the original build. Compare software, CPU and training metrics.")
    else:
        print("Byte-identical trained router.")


def setup(work, panel_only=False):
    """Prepare a fresh working directory without modifying the packaged evidence."""
    if sys.platform != "darwin" and not panel_only:
        raise SystemExit("The native experiment requires macOS and Metal. Offline verification is portable.")
    work.mkdir(parents=True, exist_ok=True)
    python = work / "env/bin/python"
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", "3.12", work / "env"], check=True)
    packages = (["requests==2.34.2", "numpy==2.2.6", "pyarrow==21.0.0", "tokenizers==0.22.2"]
                if panel_only else ["-r", ROOT / "requirements.txt"])
    subprocess.run(["uv", "pip", "install", "--python", python, *packages], check=True)
    models = work / "models"
    if panel_only:
        subprocess.run([python, ROOT / "src/fetch.py", models, "--tokenizer-only"], check=True)
    else:
        if not (work / "metal/bin/llama-server").exists():
            subprocess.run(["sh", ROOT / "engine/build.sh", work, "metal"], check=True)
        subprocess.run([python, ROOT / "src/fetch.py", models], check=True)
        if not (models / "eagle3.gguf").exists():
            subprocess.run([python, work / "patched/convert_hf_to_gguf.py", models / "eagle3",
                            "--target-model-dir", models / "tokenizer", "--outtype", "q8_0",
                            "--outfile", models / "eagle3.gguf"], check=True)
    subprocess.run([python, ROOT / "src/prepare.py", work, "--download",
                    *(["--panel-only"] if panel_only else [])], check=True)
    if (ROOT / "analysis/summary.json").exists():
        subprocess.run([python, ROOT / "src/explorer.py", "--inputs", work / "inputs/test.json",
                        "--out", work / "explorer.html"], check=True)
        print("Local viewer with the original prompts", work / "explorer.html")


def live(work, frozen, verify_only=False, probe=False, replication=False):
    """Each step gets a private output directory. New timings never overwrite the originals."""
    from analyze import one_summary, tables
    from audit import tag
    from traces import read_trace
    if sys.platform != "darwin" or not (work / "metal/bin/llama-server").is_file():
        raise SystemExit("Run 'prepare' on an Apple Silicon Mac first.")
    if "ORX_RUN_ID" in os.environ:
        raise SystemExit("Use the individual ORX stage entrypoint run.py for an ORX-managed run.")
    session = f"local-{time_ns()}"
    control = work / "control" / session
    control.mkdir(parents=True, exist_ok=False)

    def launch(part, **overrides):
        cfg = read(DATA / part / "stage.json")
        cfg.update(overrides)
        cfg.pop("binary_reference", None)
        if part != "verify":
            cfg["binary_reference"] = verification.name
        config = control / f"{part}.json"
        config.write_text(json.dumps(cfg, indent=2) + "\n")
        rid = session + "-" + part
        subprocess.run([sys.executable, ROOT / "run.py", work, config],
                       env={**os.environ, "LOCAL_QWEN_STUDY_ID": rid}, check=True)
        out = work / "runs" / rid
        assert read(out / "provenance.json")["config"] == cfg
        return out

    verification = launch("verify")
    if verify_only:
        validation = read(verification / "validation.json")
        print("Verified", validation["nonwarm_rounds"], "rounds and",
              validation["cpu_ids"], "CPU checks. Details", verification / "validation.json")
        return
    if frozen:
        model = DATA / "validation/router.bin"
        modes = read(DATA / "test/stage.json")["modes"]
        assert digest(model) == read(DATA / "test/stage.json")["weights_sha256"]
    else:
        training = launch("train")
        calibration = launch("cal")
        selection = calibration / "selection.json"
        modes = read(selection)["test_modes"]
        validation = launch("validation", train_reference=training.name, cal_reference=calibration.name,
                            training_sha256=digest(training/"train.npz"), selection_sha256=digest(selection))
        model = validation / "router.bin"
    weights = work / "weights" / (session + ".bin")
    weights.parent.mkdir(exist_ok=True)
    shutil.copyfile(model, weights)
    if probe:
        out = launch(probe, modes=modes, weights=weights.name, weights_sha256=digest(weights))
        print("New pre-sampling probabilities for divergent prompts", out / "responses.jsonl")
        if probe == "probe-extended":
            print("Controlled target logits", out / "target.npz")
        return
    test = launch("replication" if replication else "test", modes=modes,
                  weights=weights.name, weights_sha256=digest(weights))
    rows = list(map(json.loads, (test / "responses.jsonl").read_text().splitlines()))
    events = {tag(r): read_trace(test / (tag(r)+".events")) for r in rows
              if r["mode"] == "adaptive" and r["position"] == 0}
    procs = {p.stem: read(p) for p in test.glob("p*-a*.json")}
    from replication import aggregate
    calculate = aggregate if replication else one_summary
    tables(test / "analysis", calculate(rows, modes, events, procs))
    print("New test results", test / "analysis")


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions for the validation checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check", "train", "panel", "prepare", "verify",
                                               "benchmark", "full", "probe", "probe-extended", "replication"))
    parser.add_argument("--work", type=Path, default=ROOT / ".work")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.operation == "check":
        check()
    elif args.operation == "train":
        fit(work / ("refit-" + str(time_ns())))
    elif args.operation in ("panel", "prepare"):
        setup(work, args.operation == "panel")
    else:
        live(work, args.operation != "full", verify_only=args.operation == "verify",
             probe=args.operation if args.operation.startswith("probe") else None,
             replication=args.operation == "replication")


if __name__ == "__main__":
    main()
