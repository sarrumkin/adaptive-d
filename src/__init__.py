"""Model-specific source and artifact directories for Adaptive DSpark."""
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
LFM_SRC = _ROOT / "src/LFM2.5-2.6B"
QWEN_SRC = _ROOT / "src/Qwen3-1.7B"
ARTIFACTS = _ROOT / "artifacts"
LFM_ARTIFACTS = ARTIFACTS / LFM_SRC.name
QWEN_ARTIFACTS = ARTIFACTS / QWEN_SRC.name

# Model IDs contain dots and hyphens. Expose both vocabulary modules within
# this package so callers can import them without changing sys.path.
__path__.extend((str(LFM_SRC), str(QWEN_SRC)))
