"""Single-slot llama.cpp request with a warmed model and an empty prompt cache."""
import contextlib
import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.request


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextlib.contextmanager
def server(binary, target, draft, log_path, trace=False, depth=3, extra_args=(), extra_env=None, spec_type=None):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [str(binary), "-m", str(target), "--host", "127.0.0.1", "--port", str(port),
               "-c", "2048", "-np", "1", "-t", "1", "-tb", "1", "-b", "64", "-ub", "64",
               "-ngl", "99", "-fa", "on", "-fit", "off", "--no-warmup", "--no-context-shift", "--jinja"]
    mode = spec_type or ("draft-dspark" if draft else "none")
    command += ["--spec-type", mode]
    if draft:
        command += ["-md", str(draft), "-ngld", "99",
                    "-td", "1", "-tbd", "1", "--spec-draft-n-max", str(depth), "--spec-draft-p-min", "0"]
    command.extend(extra_args)
    env = os.environ.copy()
    env.update(extra_env or {})
    if trace:
        env["LLAMA_TRACE"] = "1"

    def api(endpoint, body=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/{endpoint}",
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=90) as reply:
            return json.load(reply)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        log.write("COMMAND " + json.dumps(command, ensure_ascii=False) + "\n")
        log.flush()
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 90
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if api("health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(.1)
            else:
                raise RuntimeError("llama-server startup failed: " + log_path.read_text(errors="replace")[-1800:])
            yield api
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def generate(api, ids, cap):
    request = dict(prompt=ids, n_predict=cap, temperature=0, repeat_penalty=1., seed=42,
                   samplers=["temperature"], cache_prompt=False, id_slot=0, stream=False, return_tokens=True)
    started = time.perf_counter()
    response = api("completion", request)
    seconds = time.perf_counter() - started
    timings = response["timings"]
    tokens = response["tokens"]
    native_stop = response["stop_type"]
    assert native_stop in ("eos", "limit") and response["stop"]
    assert not response.get("truncated") and timings["cache_n"] == 0
    assert timings["predicted_n"] == response["tokens_predicted"] == len(tokens)
    assert timings["prompt_n"] == len(ids) and tokens and len(tokens) <= cap
    eos_ids = [124895, 124900]
    assert (tokens[-1] in eos_ids) == (native_stop == "eos")
    assert native_stop == "eos" or len(tokens) == cap
    return dict(seconds=seconds, tokens=tokens, eos_ids=eos_ids, text=response["content"],
                stop="stop" if native_stop == "eos" else "length", native_stop=native_stop,
                content_tokens=len(tokens) - int(native_stop == "eos"), prompt_length=len(ids),
                accepted=timings.get("draft_n_accepted", 0), proposed=timings.get("draft_n", 0),
                timings=timings, tokens_cached=response.get("tokens_cached"), submitted=1, concurrent=1)
