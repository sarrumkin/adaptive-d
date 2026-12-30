"""Prepare, check and run Adaptive-DSpark or Adaptive-DFlash2 for Qwen3-1.7B on Apple Silicon."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.engine import DRAFT, TARGET, post, server
from evaluation.traces import HEADS, ROUTED, env_for
from scripts.assets import ASSETS, BUILD, obtain_file, verify
from src import QWEN_ARTIFACTS
from src.qwen_vocabulary import pack

QWEN = ASSETS["qwen"]
POLICY = QWEN_ARTIFACTS / "router"
MAIN = (TARGET, DRAFT["dspark"])


def prepare(work, *, download, baselines, python, drafter="dspark"):
    """The two-model demo needs neither the training corpora nor a Python model loader."""
    folder = work / "models"
    for name in (QWEN["files"] if baselines else (TARGET, DRAFT[drafter])):
        obtain_file(QWEN["files"][name], folder / name, download=download)
    if baselines:
        destination = folder / DRAFT["eagle3"]
        digest = QWEN["converted"][destination.name]["sha256"]
        if not destination.exists():
            converter = work / "patched/convert_hf_to_gguf.py"
            if not converter.is_file():
                raise FileNotFoundError("Run sh src/Qwen3-1.7B/build.sh first to install the pinned converter")
            with TemporaryDirectory(dir=folder) as temp:
                result = Path(temp) / destination.name
                subprocess.run([python, converter, folder / "eagle3", "--target-model-dir",
                                folder / "tokenizer", "--outtype", "q8_0", "--outfile", result],
                               check=True)
                verify(result, digest)
                result.replace(destination)
        else:
            verify(destination, digest)
    pack(work / "vocabularies")
    print(f"Verified Qwen assets in {work}")


def validate_runtime(work, mode, drafter="dspark"):
    if drafter not in ("dspark", "dflash2"):
        raise ValueError(f"No adaptive vocabulary backend for {drafter}")
    if drafter == "dflash2" and not (work / "patched/src/qrouter-dflash2.h").is_file():
        raise FileNotFoundError("Build with sh src/Qwen3-1.7B/build.sh <work> dflash2 first")
    if not (work / "metal/bin/llama-server").is_file():
        raise FileNotFoundError("Run sh src/Qwen3-1.7B/build.sh before starting Qwen")
    for name in (TARGET, DRAFT[drafter]):
        if not (work / "models" / name).is_file():
            raise FileNotFoundError("Run python3 scripts/qwen.py prepare --download first")
    manifest = json.loads((QWEN_ARTIFACTS / "vocabularies/manifest.json").read_bytes())
    for name, digest in manifest["sha256"].items():
        if name != "lexicon.npz":
            verify(work / "vocabularies" / name, digest)
    policy = QWEN_ARTIFACTS / "dflash2" if drafter == "dflash2" else POLICY
    if mode in ROUTED:
        config = json.loads((policy / "model.json").read_bytes())
        if config["policy"]["heads"] != list(HEADS):
            raise ValueError("This router expects a different vocabulary order")
        verify(policy / "router.bin", config["weights_sha256"])
        with (policy / "router.bin").open("rb") as stream:
            if stream.read(8) != (b"QDFK4v01" if drafter == "dflash2" else b"QWNK4v01"):
                raise ValueError("Weights belong to a different drafter")
    return policy / "router.bin"


def generate(work, prompt, *, limit=256, mode="round", verification="l4", trace=False, drafter="dspark"):
    if drafter == "dflash2" and verification != "l4":
        raise ValueError("Adaptive-DFlash2 requires K4/L4")
    weights = validate_runtime(work, mode, drafter)
    env = env_for(work, mode, weights=weights, verification=verification)
    if trace:
        env["QROUTER_TRACE"] = "1"
    with TemporaryDirectory(dir=work) as tmp:
        log = Path(tmp) / "server.log"
        backend = "dflash2-4" if drafter == "dflash2" else mode
        with server(work, "metal", backend, log, env) as (url, _):
            message = dict(role="user", content=prompt)
            text = post(url, "apply-template", dict(messages=[message],
                                                    chat_template_kwargs={"enable_thinking": False}))["prompt"]
            tokens = post(url, "tokenize", dict(content=text, add_special=False, parse_special=True))["tokens"]
            if not 1 <= limit <= 2048 - len(tokens):
                raise ValueError(f"{len(tokens)} prompt tokens and {limit} output tokens exceed the context "
                                 "or the requested limit is not positive")
            result = post(url, "completion", dict(prompt=tokens, n_predict=limit, temperature=0.0, seed=42,
                                                   cache_prompt=False, return_tokens=True, stream=False))
        lines = log.read_text(errors="replace").splitlines()
        if drafter == "dflash2" and not any(f"QROUTER mode={mode} " in line for line in lines):
            raise RuntimeError("The server did not activate the requested DFlash2 vocabulary")
        decisions = [line for line in lines if line.startswith("adaptive pos=")]
        return result, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafter", choices=("dspark", "dflash2"), default="dspark")
    parser.add_argument("--work", type=Path,
                        help="Directory holding the Metal build and local models")
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("prepare", help="Verify model weights and expand vocabulary files")
    setup.add_argument("--download", action="store_true", help="Download missing pinned files")
    setup.add_argument("--baselines", action="store_true", help="Also prepare EAGLE-3, DFlash2 and tokenizer")
    setup.add_argument("--converter-python", type=Path, default=Path(sys.executable))
    run = commands.add_parser("run", help="Generate one answer with Qwen3")
    run.add_argument("prompt")
    run.add_argument("--mode", choices=HEADS + ROUTED, default="round")
    run.add_argument("--verification", choices=("l4", "l2"), default="l4")
    run.add_argument("--max-tokens", type=int, default=256)
    run.add_argument("--trace", action="store_true", help="Print round decisions to stderr")
    args = parser.parse_args()
    work = (args.work or BUILD / ("dflash2" if args.drafter == "dflash2" else "qwen")).resolve()
    try:
        if args.action == "prepare":
            prepare(work, download=args.download, baselines=args.baselines, python=args.converter_python,
                    drafter=args.drafter)
        else:
            if not 1 <= args.max_tokens < 2048:
                parser.error("--max-tokens must be between 1 and 2047")
            result, decisions = generate(work, args.prompt, limit=args.max_tokens, mode=args.mode,
                                         verification=args.verification, trace=args.trace, drafter=args.drafter)
            print(result["content"])
            for line in decisions:
                print(line, file=sys.stderr)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
