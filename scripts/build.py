"""Build the single-slot Adaptive-DSpark server for LFM2.5-2.6B on Apple Silicon."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.assets import ASSETS, BUILD, SERVER, obtain
from src import LFM_SRC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local b11201 source tarball for offline builds")
    parser.add_argument("-j", "--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    BUILD.mkdir(exist_ok=True)
    archive = obtain("source", args.archive or BUILD / "llama.cpp.tar.gz", download=args.archive is None)
    commit = ASSETS["source"]["url"].split("/")[-1]
    src = BUILD / "llama.cpp"
    runtime = BUILD / "runtime"
    marker = ".adaptive-dspark-build"
    if src.exists() and not (src / marker).is_file():
        parser.error(f"{src} is not a generated directory. Move it before building.")
    # Always apply the patch to clean upstream sources. Keep CMake's object cache.
    with TemporaryDirectory(dir=BUILD) as temp:
        subprocess.run(["tar", "-xzf", archive, "--strip-components=1", "-C", temp], check=True)
        subprocess.run(["patch", "-p1", "-i", LFM_SRC / "patches/llama.cpp.patch"], cwd=temp, check=True)
        for directory in ("router", "verification"):
            for file in (LFM_SRC / directory).glob("*"):
                if file.suffix in (".h", ".cpp"):
                    shutil.copy2(file, Path(temp) / "src")
        (Path(temp) / marker).write_text(commit)
        if src.exists():
            shutil.rmtree(src)
        Path(temp).rename(src)
    # Keep upstream version detection from picking up the enclosing repository.
    os.environ["GIT_CEILING_DIRECTORIES"] = str(BUILD)
    subprocess.run(["cmake", "-S", src, "-B", runtime, "-DCMAKE_BUILD_TYPE=Release",
                    "-DGGML_METAL=ON", "-DGGML_ACCELERATE=ON", "-DLLAMA_BUILD_TESTS=OFF",
                    "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_UI=OFF",
                    "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_NUMBER=11201",
                    f"-DLLAMA_BUILD_COMMIT={commit}"], check=True)
    subprocess.run(["cmake", "--build", runtime, "--target", "llama-server", "-j", str(args.jobs)], check=True)
    print(SERVER)


if __name__ == "__main__":
    main()
