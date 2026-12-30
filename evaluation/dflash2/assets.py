"""Prepare one opt-in build and verify identical inputs in each local ORX snapshot."""
import hashlib
from importlib.metadata import version
import json
import os
import platform
import shutil
import subprocess

from evaluation.design import DSPARK_RESULTS, ROOT, protocol_sha256, read, save, sha
from evaluation.engine import DRAFT, TARGET
from evaluation.humaneval import panel as human
from scripts.assets import ASSETS
from src import QWEN_ARTIFACTS, QWEN_SRC
from training.qwen import load
from .design import DSPARK, MAGIC, POLICY, PROTOCOL, fixed_lock, sources


def verify_files(root, expected):
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"{name} does not match the recorded SHA-256")


def engine_identity(work):
    folder = work / "metal/bin"
    binaries = {f.name: sha(f) for f in sorted(folder.iterdir()) if not f.is_symlink() and f.is_file()
                and (f.name.endswith(".dylib") or f.name == "llama-server")}
    if "llama-server" not in binaries:
        raise FileNotFoundError("Missing server")
    files = ("src/models/dflash2.cpp", "common/speculative.cpp", "src/qrouter.cpp", "src/qrouter.h",
             "src/qrouter-policy.h", "src/qrouter-dflash2.h", "src/models/dspark.cpp", "src/CMakeLists.txt",
             "tools/server/server-common.h", "tools/server/server-common.cpp", "tools/server/server-context.cpp")
    return dict(binaries=binaries, patched={f: sha(work / "patched" / f) for f in files},
                sources=sources(), upstream=ASSETS["qwen"]["source"])


def expected_inputs():
    assets = ASSETS["qwen"]
    files = {**assets["files"], **assets["converted"]}
    expected = {"models/" + key: files[key]["sha256"]
                for key in [TARGET, *DRAFT.values(), "tokenizer/tokenizer.json"]}
    vocab = read(QWEN_ARTIFACTS / "vocabularies/manifest.json")["sha256"]
    expected.update({"vocabularies/" + key: value for key, value in vocab.items() if key != "lexicon.npz"})
    panel = read(ROOT / "evaluation/data/manifest.json")["inputs"]
    expected.update({"inputs/" + k: v for k, v in panel.items()})
    return expected


def build_directory(work):
    return work / hashlib.sha256(json.dumps(sources(), sort_keys=True).encode()).hexdigest()


def prepare(work, cache, launch):
    """Use a separate content-addressed build. Never modify the DSpark cache."""
    work = build_directory(work)
    work.mkdir(parents=True, exist_ok=True)
    for folder in ("inputs", "models", "vocabularies"):
        link = work / folder
        origin = (cache / folder).resolve(strict=True)
        if not link.exists():
            link.symlink_to(origin, target_is_directory=True)
        if link.resolve() != origin:
            raise ValueError(f"Unexpected {folder} cache")
    expected = expected_inputs()
    verify_files(work, expected)
    if sha(DSPARK) != read(DSPARK_RESULTS / "locked.json")["weights_sha256"]:
        raise ValueError("The previous Adaptive-DSpark weights have changed")
    built = work / "engine.json"
    if not built.exists():
        archive = work / "llama.tar.gz"
        if not archive.exists():
            shutil.copyfile(cache / archive.name, archive)
        verify_files(work, {archive.name: ASSETS["qwen"]["source"]["sha256"]})
        subprocess.run(["sh", QWEN_SRC / "build.sh", work, "dflash2"], check=True, cwd=ROOT)
        save(built, engine_identity(work))
    engine = engine_identity(work)
    if engine != read(built):
        raise ValueError("Cached runtime differs from its manifest")
    info = dict(launch=launch, run=os.environ["ORX_RUN_ID"], experiment=os.environ["ORX_EXPERIMENT"],
                revision=os.environ["ORX_COMMIT"], hardware=subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                macos=platform.mac_ver()[0], python=platform.python_version(), engine=engine,
                node=subprocess.check_output(["node", "--version"], text=True).strip(),
                compiler=subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
                packages={name: version(name) for name in ("numpy", "mlx", "mlx-metal", "gguf",
                                                           "tokenizers", "sacrebleu")},
                inputs=expected, humaneval=sha(human.INDEX), dspark=sha(DSPARK),
                protocol_sha256=protocol_sha256(PROTOCOL))
    return work, info


def validate_locked(policy=POLICY):
    model = read(policy / "model.json")
    selection = read(policy / "selection.json")
    lock = read(policy / "locked.json")
    if lock != fixed_lock(model, selection):
        raise ValueError("Evaluation design changed since training")
    if sha(policy / "router.bin") != lock["weights_sha256"]:
        raise ValueError("Unexpected DFlash2 policy")
    if model["dependencies"]["selection.json"] != sha(policy / "selection.json"):
        raise ValueError("Selection differs from training")
    _, costs, rate = load(policy / "router.bin", magic=MAGIC)
    if costs.tolist() != lock["policy"]["prices_ms"] or rate != lock["policy"]["lambda"]:
        raise ValueError("Router utility differs from calibration")
    return lock
