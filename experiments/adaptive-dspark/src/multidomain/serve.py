"""Choose an available DSpark head from a plain user request, then generate in one native process."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from guarded import NEW_METHOD
from open_set import CapabilityRouter
from router import CANDIDATES

DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
ROOT = DATA.parents[3]
sys.path.insert(0, str(ROOT / "experiments/drafter-pruning/scripts"))
from multidomain_benchmark import complete
from transport import server


class AvailableRouter:
    def __init__(self, directory, policy):
        self.model = None if policy == "stock" else CapabilityRouter(library=ROOT / "tmp/multidomain-input/langid.dylib")
        self.available = {"stock"}
        for head, metadata in json.loads((DATA / "heads.json").read_bytes()).items():
            path = directory / f"{metadata['id']}.bin"
            try:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except (FileNotFoundError, PermissionError, IsADirectoryError):
                continue
            if digest == metadata["sha256"]:
                self.available.add(head)

    def predict(self, prompt, method):
        if method == "stock":
            return "stock"
        selected = self.model.predict(prompt, method)
        return selected if selected in self.available else "stock"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*", help="Requests in queue order. With no arguments, read one request per line.")
    parser.add_argument("--policy", choices=CANDIDATES + ("stock", "legacy", NEW_METHOD, "quoted", "open"),
                        help="Override the policy admitted on held-out data.")
    parser.add_argument("--route-only", action="store_true", help="Print one selected head per request.")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--head-dir", type=Path, default=ROOT / "tmp/multidomain-input/heads")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 2048:
        parser.error("--max-tokens must be between 1 and 2048")

    policy = args.policy or json.loads((DATA / "deployment.json").read_bytes())["policy"]
    directory = args.head_dir.resolve()
    router = AvailableRouter(directory, policy)
    prompts = args.prompts or (t.strip() for t in sys.stdin if t.strip())
    if args.route_only:
        for prompt in prompts:
            print(router.predict(prompt, policy), flush=True)
        return

    base = ROOT / "experiments/drafter-pruning/local-assets/models"
    with tempfile.TemporaryDirectory() as work:
        with server(
            ROOT / "tmp/multidomain-build/bin/llama-server", base / "LFM2.5-2.6B-Q8_0.gguf",
            base / "LFM2.5-2.6B-DSpark-Q8_0.gguf", Path(work) / "server.log", depth=2,
            extra_args=("--load-mode", "none"),
            extra_env={"DSPARK_ADAPTIVE_DIR": str(directory), "LLAMA_DSPARK_NATIVE_D2T": "0"},
        ) as api:
            for prompt in prompts:
                response = complete(api, router, policy, prompt, args.max_tokens)
                print(json.dumps({"head": response["head"], "text": response["text"], "stop": response["native_stop"]},
                                 ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
