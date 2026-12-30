"""Generate one response with Adaptive-DSpark and LFM2.5-2.6B on Apple Silicon."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.assets import ASSETS, BUNDLE, SERVER, model_path, verify

VERIFICATION_MODES = ("l4", "l2")


@contextmanager
def server(mode="l4", trace=False):
    if mode not in VERIFICATION_MODES:
        raise ValueError("Verification mode must be l4 or l2")
    for path in (SERVER, BUNDLE, model_path("target"), model_path("drafter")):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run scripts/build.py and scripts/prepare.py first.")
    verify(BUNDLE, ASSETS["bundle_sha256"])
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [SERVER, "-m", model_path("target"), "-md", model_path("drafter"),
               "--host", "127.0.0.1", "--port", str(port),
               "-c", "4096", "-np", "1", "-t", "1", "-tb", "1", "-b", "64", "-ub", "64",
               "-ngl", "99", "-ngld", "99", "-td", "1", "-tbd", "1", "-fa", "on", "-fit", "off",
               "--no-warmup", "--no-context-shift", "--jinja", "--load-mode", "none",
               "--spec-type", "draft-dspark", "--spec-draft-n-max", "4", "--spec-draft-p-min", "0"]
    env = dict(os.environ, ADAPTIVE_BUNDLE=str(BUNDLE), ADAPTIVE_VERIFICATION=mode)
    if trace:
        env["ADAPTIVE_TRACE"] = "1"

    def api(endpoint, **body):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/{endpoint}", data=json.dumps(body).encode() if body else None,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as reply:
            return json.load(reply)

    with tempfile.TemporaryDirectory() as work:
        log = Path(work) / "server.log"
        with log.open("w") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 90
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if api("health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("llama-server failed to start")
            yield api
        except (OSError, RuntimeError) as error:
            raise RuntimeError(f"{error}\n{log.read_text(errors='replace')[-1800:]}") from error
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if trace:
                for line in log.read_text(errors="replace").splitlines():
                    if line.startswith("adaptive pos="):
                        print(line, file=sys.stderr)


def generate(api, prompt, limit):
    text = api("apply-template", messages=[dict(role="user", content=prompt)],
               chat_template_kwargs={"enable_thinking": False})["prompt"]
    tokens = api("tokenize", content=text, add_special=False, parse_special=True)["tokens"]
    if not tokens or tokens[0] != 124899 or tokens[-1] != 124901 or 124894 in tokens:
        raise ValueError("Unexpected LFM chat template")
    # Include BOS once and close the thinking span before the response.
    ids = [124894, *tokens, 124902, 8]
    if len(ids) + limit > 4096:
        raise ValueError(f"Prompt ({len(ids)} tokens) and output limit exceed the 4096-token context")
    return api("completion", prompt=ids, n_predict=limit, temperature=0, repeat_penalty=1.0,
               seed=42, samplers=["temperature"], cache_prompt=False, id_slot=0,
               stream=False, return_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--verification", choices=VERIFICATION_MODES, default="l4",
                        help="Verify up to 4 (default) or 2 proposals per DSpark round")
    parser.add_argument("--max-tokens", type=int, default=256, help="Response token cap (default 256)")
    parser.add_argument("--trace", action="store_true", help="Print round decisions to stderr")
    args = parser.parse_args()
    if not 1 <= args.max_tokens < 4096:
        parser.error("--max-tokens must be between 1 and 4095")
    try:
        with server(args.verification, args.trace) as api:
            response = generate(api, args.prompt, args.max_tokens)
        print(response["content"])
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
