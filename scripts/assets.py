"""Files shared by the standalone builder, packer and launcher."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from src import ARTIFACTS

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
ASSETS = json.loads((ARTIFACTS / "assets.json").read_text())
BUNDLE = BUILD / "adaptive.bin"
SERVER = BUILD / "runtime/bin/llama-server"


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def model_path(role):
    return BUILD / ASSETS[role]["url"].split("/")[-1]


def obtain(role, path, *, download):
    return obtain_file(ASSETS[role], path, download=download)


def obtain_file(entry, path, *, download):
    """Verify a pinned file and install it atomically if downloads are enabled."""
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Supply the pinned file or use --download.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as temp:
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output",
                            temp.name, entry["url"]], check=True)
            verify(Path(temp.name), entry["sha256"])
            path.hardlink_to(temp.name)
    else:
        verify(path, entry["sha256"])
    return path
