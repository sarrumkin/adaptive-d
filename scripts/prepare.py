"""Pack the five LFM2.5-2.6B draft heads from the original Q8_0 files."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.assets import ASSETS, BUILD, BUNDLE, model_path, obtain, verify
from src import LFM_ARTIFACTS
from src.lfm_vocabulary import pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing GGUFs from Liquid AI")
    parser.add_argument("--models", type=Path, default=BUILD, help="Local folder with both GGUFs")
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    inputs = []
    for role in ("target", "drafter"):
        dest = model_path(role)
        source = obtain(role, args.models / dest.name, download=args.download)
        if source.absolute() != dest.absolute():
            if dest.is_symlink():
                dest.unlink()
            if dest.exists():
                verify(dest, ASSETS[role]["sha256"])
            else:
                dest.symlink_to(source.resolve())
        inputs.append(dest)
    config = json.loads((LFM_ARTIFACTS / "router/model.json").read_text())
    verify(LFM_ARTIFACTS / "router/weights.npz", config["weights_sha256"])
    verify(LFM_ARTIFACTS / "vocabularies/lexicon.npz", ASSETS["lexicon_sha256"])
    with TemporaryDirectory(dir=BUILD) as temp:
        output = Path(temp) / BUNDLE.name
        pack(*inputs, LFM_ARTIFACTS, output)
        verify(output, ASSETS["bundle_sha256"])
        output.replace(BUNDLE)
    print(f"Verified {BUNDLE} ({BUNDLE.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
