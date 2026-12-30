"""Prepare, check and run Adaptive-DSpark or Adaptive-DFlash2 for Qwen3-1.7B on Apple Silicon."""
import argparse
import json
from pathlib import Path
from shlex import quote
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.engine import DRAFT, TARGET, post, server
from evaluation.traces import HEADS, ROUTED, env_for
from scripts.assets import ASSETS, BUILD, obtain_file, verify
from src import QWEN_ARTIFACTS
from src.qwen_routers import ROUTERS
from src.qwen_vocabulary import pack

QWEN = ASSETS["qwen"]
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
    """Validate the selected backend before starting a potentially expensive server."""
    if drafter not in ROUTERS:
        raise ValueError(f"No adaptive vocabulary backend for {drafter}")
    if mode not in HEADS + ROUTED:
        raise ValueError(f"Unknown vocabulary mode: {mode}")
    spec = ROUTERS[drafter]
    directory = quote(str(work))
    needs_patch = drafter == "dflash2" and not (work / "patched/src/qrouter-dflash2.h").is_file()
    if needs_patch or not (work / "metal/bin/llama-server").is_file():
        raise FileNotFoundError(f"Build with sh src/Qwen3-1.7B/build.sh {directory} {drafter}")
    prepare_cmd = f"python3 scripts/qwen.py --drafter {drafter} --work {directory} prepare"
    for name in (TARGET, DRAFT[drafter]):
        if not (work / "models" / name).is_file():
            raise FileNotFoundError(f"Missing {name}. Run {prepare_cmd} --download")
    manifest = json.loads((QWEN_ARTIFACTS / "vocabularies/manifest.json").read_bytes())
    for name, digest in manifest["sha256"].items():
        if name != "lexicon.npz":
            path = work / "vocabularies" / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing {name}. Run {prepare_cmd}")
            verify(path, digest)
    weights = spec.directory / "router.bin"
    if mode in ROUTED:
        config = json.loads((spec.directory / "model.json").read_bytes())
        if config["policy"]["heads"] != list(HEADS):
            raise ValueError("This router expects a different vocabulary order")
        verify(weights, config["weights_sha256"])
        with weights.open("rb") as stream:
            if stream.read(len(spec.magic)) != spec.magic:
                raise ValueError("Weights belong to a different drafter")
    return weights


def generate(work, prompt, *, limit=256, mode="round", verification="l4", trace=False, drafter="dspark"):
    if drafter == "dflash2" and verification != "l4":
        raise ValueError("Adaptive-DFlash2 requires K4/L4")
    weights = validate_runtime(work, mode, drafter)
    env = env_for(work, mode, weights=weights, verification=verification)
    if trace:
        env["QROUTER_TRACE"] = "1"
    with TemporaryDirectory(dir=work) as tmp:
        log = Path(tmp) / "server.log"
        # The server flag selects the draft model. QROUTER_MODE independently
        # chooses its vocabulary policy. Both drafters propose four tokens.
        backend = f"{drafter}-4"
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
    parser.add_argument("--drafter", choices=tuple(ROUTERS), default="dspark",
                        help="Draft model and matching router (default: dspark)")
    parser.add_argument("--work", type=Path,
                        help="Build and models directory (default: build/qwen or build/dflash2)")
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("prepare", help="Verify model weights and expand vocabulary files",
                                description="Prepare the target, selected drafter and token lists.")
    setup.add_argument("--download", action="store_true", help="Download missing pinned files")
    setup.add_argument("--baselines", action="store_true", help="Prepare all evaluation baselines and the tokenizer")
    setup.add_argument("--converter-python", type=Path, default=Path(sys.executable),
                       help="Python environment for EAGLE-3 conversion with --baselines")
    run = commands.add_parser("run", help="Generate one answer with Qwen3",
                              description="Generate one answer using the selected Qwen drafter.",
                              epilog="Use --drafter dflash2 before run for Adaptive-DFlash2. See docs/usage.md.")
    run.add_argument("prompt")
    run.add_argument("--mode", choices=HEADS + ROUTED, default="round",
                     help="Choose before each block (round, default), once per answer (once), "
                          "only among Full and FR32 (general) or 8K lists (specialists), "
                          "or force a named vocabulary")
    run.add_argument("--verification", choices=("l4", "l2"), default="l4",
                     help="Maximum tokens to verify (l2 is available for DSpark only)")
    run.add_argument("--max-tokens", type=int, default=256, help="Response token cap (default 256)")
    run.add_argument("--trace", action="store_true", help="Print round decisions to stderr")
    args = parser.parse_args()
    work = (args.work or BUILD / ROUTERS[args.drafter].build_dir).resolve()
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
