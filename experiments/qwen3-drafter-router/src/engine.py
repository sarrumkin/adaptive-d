"""Single-slot llama-server. Preserve token IDs and times before aggregating."""
from contextlib import contextmanager
import json
import os
import re
import socket
import subprocess
import time
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import URLError

from prepare import render

TARGET = "Qwen3-1.7B-Q8_0.gguf"
DRAFT = {"dspark": "Qwen3-1.7B-DSpark-Q8_0.gguf", "dflash2": "qwen3-17b-dflash2-Q8_0.gguf",
         "eagle3": "eagle3.gguf"}
WARM = "Write the names of the months in English, one per line."
LOCAL = build_opener(ProxyHandler({}))


def status():
    def read(*args):
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()

    pressure = int(read("sysctl", "-n", "kern.memorystatus_vm_pressure_level"))
    thermal = read("pmset", "-g", "therm")
    battery = read("pmset", "-g", "batt")
    limits = re.findall(r"(?:CPU_Speed_Limit|CPU_Scheduler_Limit)\s*=\s*(\d+)", thermal)
    return dict(pressure=pressure, cpu_limit=min(map(int, limits), default=100), ac="AC Power" in battery)


def ready():
    while True:
        state = status()
        if state["ac"] and state["pressure"] < 4 and state["cpu_limit"] == 100:
            return state
        print("Waiting for mains power, memory and cooling", state)
        time.sleep(30)


def tps(rows):
    return sum(max(0, len(r["tokens"]) - 1) for r in rows) * 1000 / sum(
        r["timings"]["predicted_ms"] for r in rows)


def post(url, method, data=None):
    req = Request(url + "/" + method, data=json.dumps(data).encode() if data is not None else None,
                  headers={"Content-Type": "application/json"})
    with LOCAL.open(req, timeout=120) as conn:
        return json.load(conn)


def command(work, build, mode, port):
    cmd = [str(work / build / "bin/llama-server"), "-m", str(work / "models" / TARGET),
           "-ngl", "99", "-np", "1", "-c", "2048", "-t", "1", "-tb", "1", "-td", "1", "-tbd", "1",
           "-fa", "on", "--no-warmup", "--no-context-shift", "--no-cache-prompt", "--cache-ram", "0",
           "--no-ui", "--load-mode", "none", "--slots", "--host", "127.0.0.1", "--port", str(port)]
    if mode != "ar":
        name, k = mode.split("-") if mode.split("-")[0] in DRAFT else ("dspark", "4")
        cmd.extend(["-md", str(work / "models" / DRAFT[name]), "-ngld", "99",
                    "--spec-type", "draft-" + name, "--spec-draft-n-max", k,
                    "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"])
    return cmd


@contextmanager
def server(work, build, mode, log, extra):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = command(work, build, mode, port)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "QROUTER_"))}
    with log.open("wb") as stream:
        stream.write((json.dumps(cmd).replace(str(work), "$WORK") + "\n").encode())
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                cwd=work, env={**env, **extra})
        try:
            start = time.monotonic()
            while time.monotonic() - start < 120:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited with {proc.returncode}")
                try:
                    if post(url, "health").get("status") == "ok":
                        break
                except (URLError, OSError):
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError("llama-server health")
            slots = post(url, "slots")
            assert len(slots) == 1 and slots[0]["id"] == 0 and slots[0]["n_ctx"] == 2048, slots
            assert bool(slots[0]["speculative"]) == (mode != "ar"), slots
            yield url, time.monotonic() - start
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def verify_template(url, row):
    body = {"messages": [{"role": "user", "content": row["prompt"]}],
            "chat_template_kwargs": {"enable_thinking": False}}
    templated = post(url, "apply-template", body)["prompt"]
    text = render(row["prompt"])
    req = {"content": text, "add_special": False, "parse_special": True}
    assert post(url, "tokenize", req)["tokens"] == row["tokens"], row["id"]
    if templated != text:
        raise ValueError(f"{row['id']} template tail {templated[-80:]!r}, expected {text[-80:]!r}")


def complete(url, row, cap=128, top_n=0, tokenizer=None):
    body = {"prompt": row["tokens"], "n_predict": cap, "cache_prompt": False,
            "return_tokens": True, "temperature": 0.0, "seed": 42, "stream": False}
    if top_n:
        body.update(n_probs=top_n, post_sampling_probs=False)
    start = time.perf_counter_ns()
    res = post(url, "completion", body)
    elapsed = (time.perf_counter_ns() - start) / 1e9
    timing, tokens = res["timings"], res["tokens"]
    assert res["id_slot"] == 0 and timing["cache_n"] == 0 and not res["truncated"], res
    assert len(tokens) == res["tokens_predicted"] == timing["predicted_n"] <= cap, res
    assert len(row["tokens"]) == timing["prompt_n"] and timing["predicted_ms"] > 0, res
    assert res["stop_type"] in ("eos", "limit") and len(tokens) > 0, res
    record = dict(id=row["id"], family=row["family"], position=row["position"], tokens=tokens,
                  stop=res["stop_type"], slot=res["id_slot"], timings=timing, wall_s=elapsed)
    if top_n:
        predictions = res["completion_probabilities"]
        # server_context::process_token retains all IDs, but only appends probability
        # records at complete UTF-8 boundaries. Never shift later records by guessing.
        assert "\ufffd" not in tokenizer.decode(tokens, skip_special_tokens=False)
        positions = [i for i in range(len(tokens)) if not tokenizer.decode(
            tokens[:i+1], skip_special_tokens=False).endswith("\ufffd")]
        record["probability_ids"] = [p["id"] for p in predictions]
        assert record["probability_ids"] == [tokens[i] for i in positions], (positions, record["probability_ids"])
        record["top"] = [None] * len(tokens)
        for i, p in zip(positions, predictions):
            record["top"][i] = [[c["id"], c["logprob"]] for c in p["top_logprobs"]]
    return record


def input_row(tok, text, i):
    return dict(id=f"dev/{i}", family="dev", position=i, prompt=text,
                tokens=tok.encode(render(text), add_special_tokens=False).ids)
