"""Qwen router formats shared by training, evaluation and the demo."""

from dataclasses import dataclass
from pathlib import Path

from src import QWEN_ARTIFACTS


@dataclass(frozen=True)
class RouterSpec:
    directory: Path
    magic: bytes
    build_dir: str


# The two networks have the same tensor shapes, but each was trained on its
# own drafter's hidden states. Check the header even when dimensions match.
ROUTERS = {
    "dspark": RouterSpec(QWEN_ARTIFACTS / "router", b"QWNK4v01", "qwen"),
    "dflash2": RouterSpec(QWEN_ARTIFACTS / "dflash2", b"QDFK4v01", "dflash2"),
}
