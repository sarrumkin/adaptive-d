"""LFM2.5 b11201, one server per cell, native direct-answer template.

Apply lfm.patch inside the isolated run snapshot before scripts/build.py.
The stock demo only supports Round. This adapter also measures fixed heads,
Once, stock DSpark and n-gram. It never uses Qwen draft models or token IDs.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import time
from urllib.error import URLError

from scripts.assets import ASSETS, BUILD as DEFAULT_BUILD, model_path
from ..design import save, sha
from ..engine import WARM, post, ready, status, tps
from ..traces import HEADS

BUILD = Path(os.environ.get("LFM_BENCH_BUILD", DEFAULT_BUILD)).resolve()
SERVER = BUILD / "runtime/bin/llama-server"
CONTEXT = 2048
LIVE = ("full", "fr32", "python", "once", "round")
EOS = (124895, 124900)


def lfm_assets(work):
    """Fingerprint one shared build and verify all externally supplied weights."""
    expected = {model_path(role).name: ASSETS[role]["sha256"] for role in ("target", "drafter")}
    expected["adaptive.bin"] = ASSETS["bundle_sha256"]
    for name, digest in expected.items():
        if sha(work / name) != digest:
            raise ValueError(f"Unexpected LFM asset {name}")
    revision = (BUILD / "llama.cpp/.adaptive-dspark-build").read_text().strip()
    if revision != ASSETS["source"]["url"].split("/")[-1]:
        raise ValueError("Unexpected LFM llama.cpp revision")
    binaries = {p.name: sha(p) for p in SERVER.parent.iterdir()
                if not p.is_symlink() and p.is_file() and (p.suffix == ".dylib" or p == SERVER)}
    if SERVER.name not in binaries:
        raise FileNotFoundError(SERVER)
    return dict(inputs=expected, binaries=binaries, revision=revision,
                patch_sha256=sha(Path(__file__).with_name("lfm.patch")),
                engine=dict(k=4, verification="l4", context=CONTEXT, batch=64, slots=1, greedy=True))


def _command(work, mode, port, events):
    cmd = [str(SERVER), "-m", str(work / model_path("target").name), "--host", "127.0.0.1",
           "--port", str(port), "-c", str(CONTEXT), "-np", "1", "-t", "1", "-tb", "1",
           "-b", "64", "-ub", "64", "-ngl", "99", "-fa", "on", "-fit", "off", "--no-warmup",
           "--no-context-shift", "--jinja", "--load-mode", "none", "--no-cache-prompt",
           "--cache-ram", "0", "--no-ui", "--slots"]
    extra = {}
    if mode == "ar":
        cmd.extend(["--spec-type", "none"])
    elif re.fullmatch(r"ngram-[1-9]\d*-[1-9]\d*", mode):
        _, n, m = mode.split("-")
        cmd.extend(["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", n,
                    "--spec-ngram-simple-size-m", m, "--spec-ngram-simple-min-hits", "1"])
    elif mode in LIVE or re.fullmatch(r"dspark-[1-9]\d*", mode):
        k = "4" if mode in LIVE else mode.split("-")[1]
        cmd.extend(["-md", str(work / model_path("drafter").name), "-ngld", "99", "-td", "1",
                    "-tbd", "1", "--spec-type", "draft-dspark", "--spec-draft-n-max", k,
                    "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"])
        if mode in LIVE:
            extra = dict(ADAPTIVE_BUNDLE=str(work / "adaptive.bin"), ADAPTIVE_MODE=mode,
                         ADAPTIVE_EVENTS=str(events), ADAPTIVE_VERIFICATION="l4")
    else:
        raise ValueError(f"Unsupported LFM mode {mode}")
    return cmd, extra


@contextmanager
def _server(work, out, mode, tag):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd, extra = _command(work, mode, port, out / f"{tag}.events")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ADAPTIVE_", "LLAMA_ARG_", "LLAMA_DFLASH_", "LLAMA_DSPARK_", "QROUTER_"))}
    log = out / f"{tag}.log"
    with log.open("wb") as stream:
        stream.write((json.dumps(dict(cmd=cmd, extra=extra)) + "\n").encode())
        stream.flush()
        proc = subprocess.Popen(cmd, cwd=out, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, env={**env, **extra})
        try:
            start = time.monotonic()
            while time.monotonic() - start < 120:
                if proc.poll() is not None:
                    raise RuntimeError(f"LFM server exited {proc.returncode}: {log.read_text(errors='replace')[-1800:]}")
                try:
                    if post(url, "health").get("status") == "ok":
                        break
                except (URLError, OSError):
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError("LFM server health")
            slots = post(url, "slots")
            assert len(slots) == 1 and slots[0]["id"] == 0 and slots[0]["n_ctx"] == CONTEXT, slots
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


def _tokenize(url, prompt):
    # Same native single turn and explicitly closed thinking span as scripts/run.py.
    template = post(url, "apply-template", dict(messages=[dict(role="user", content=prompt["prompt"])],
                                               chat_template_kwargs={"enable_thinking": False}))["prompt"]
    native = post(url, "tokenize", dict(content=template, add_special=False, parse_special=True))["tokens"]
    if not native or native[0] != 124899 or native[-1] != 124901 or 124894 in native:
        raise ValueError("Unexpected LFM template")
    ids = [124894, *native, 124902, 8]
    digest = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
    if (len(ids) + 128 + 9 > CONTEXT or int(prompt.get("input_tokens", len(ids))) != len(ids)
            or prompt.get("ids_sha256", digest) != digest):
        raise ValueError(f"Unexpected LFM input {prompt['id']}")
    return ids, digest


def lfm_panel(work, out, prompts):
    """Tokenize the whole panel with the LFM server without generating any outputs."""
    inputs = {}
    with _server(work, out, "ar", "lfm-panel") as (url, _):
        for prompt in prompts:
            ids, digest = _tokenize(url, prompt)
            if prompt["id"] in inputs:
                raise ValueError(f"Duplicate input {prompt['id']}")
            inputs[prompt["id"]] = dict(input_tokens=len(ids), ids_sha256=digest)
    return inputs


def _complete(url, row, ids, cap):
    # Frozen LFM sampler chain, matching the original LFM calibration.
    body = dict(prompt=ids, n_predict=cap, temperature=0, repeat_penalty=1., seed=42,
                samplers=["temperature"], cache_prompt=False, id_slot=0, stream=False, return_tokens=True)
    start = time.perf_counter_ns()
    res = post(url, "completion", body)
    elapsed = (time.perf_counter_ns() - start) / 1e9
    timing, tokens, stop = res["timings"], res["tokens"], res["stop_type"]
    assert res["id_slot"] == 0 and timing["cache_n"] == 0 and not res["truncated"]
    assert len(ids) == timing["prompt_n"] and res["stop"] and stop in ("eos", "limit")
    assert 0 < len(tokens) == res["tokens_predicted"] == timing["predicted_n"] <= cap
    assert (tokens[-1] in EOS) == (stop == "eos") and not any(i in EOS for i in tokens[:-1])
    assert stop == "eos" or len(tokens) == cap
    assert timing["predicted_ms"] > 0 or (len(tokens) == 1 and timing["predicted_ms"] == 0)
    return dict(id=row["id"], family=row["family"], position=row["position"], tokens=tokens, stop=stop,
                slot=res["id_slot"], timings=timing, wall_s=elapsed, heads=[])


def _check_events(path, mode, rows):
    """Check all choices including warmup, request resets and verified prefixes."""
    events = iter(struct.iter_unpack("<9i", path.read_bytes()))
    for rid, row in enumerate(rows):
        t, tokens = row["timings"], row["tokens"]
        previous, proposals, total = None, [], 0
        for _ in range(t.get("draft_rounds", 0)):
            request, position, head, anchor, length, *draft = next(events)
            offset = position - t["prompt_n"]
            assert request == rid and 0 <= head < len(HEADS) and 1 <= length <= 4
            assert 0 <= offset < len(tokens) and tokens[offset] == anchor
            assert all(0 <= i < 128000 for i in draft)
            if previous is None:
                assert offset == 0
            else:
                accepted = offset - previous - 1
                assert 0 <= accepted <= len(proposals)
                assert proposals[:accepted] == tokens[previous + 1:offset]
            if mode in HEADS:
                assert head == HEADS.index(mode)
            if mode == "once" and row["heads"]:
                assert head == row["heads"][0]
            row["heads"].append(head)
            previous, proposals = offset, draft[:length]
            total += length
        assert total == t.get("draft_n", 0)
    assert next(events, None) is None


def _cell(work, out, job, prompts, attempt):
    split, rep, block, mode = job
    tag = f"{split}-p{rep}-b{block:02d}-{mode}-a{attempt}"
    print("begin", tag, len(prompts))
    state = ready()
    hashes, rows = {}, []
    with _server(work, out, mode, tag) as (url, startup):
        warm_row = dict(id="dev/-1", family="dev", position=-1, prompt=WARM)
        warm_ids, _ = _tokenize(url, warm_row)
        prepared = []
        for prompt in prompts:
            ids, hashes[prompt["id"]] = _tokenize(url, prompt)
            prepared.append((prompt, ids))
        warm = _complete(url, warm_row, warm_ids, 24)
        for prompt, ids in prepared:
            response = _complete(url, prompt, ids, 128)
            rows.append(dict(mode=mode, split=split, rep=rep, block=block, tag=tag, **response))
    after = status()
    if mode in LIVE:
        _check_events(out / f"{tag}.events", mode, [warm, *rows])
    # n-gram legitimately falls back to one-token decoding without a match.
    maximum = max(r["timings"].get("draft_max_actual", 0) for r in rows)
    if mode.startswith("ngram-"):
        assert maximum <= int(mode.split("-")[2])
    else:
        expected = 0 if mode == "ar" else (4 if mode in LIVE else int(mode.split("-")[1]))
        assert maximum == expected, (mode, maximum, expected)
    drafts = sum(r["timings"].get("draft_n", 0) for r in rows)
    accepted = sum(r["timings"].get("draft_n_accepted", 0) for r in rows)
    assert 0 <= accepted <= drafts
    meta = dict(tag=tag, before=state, after=after, startup_s=startup, warm=warm, input_hashes=hashes,
                draft_n=drafts, accepted=accepted, tps=tps(rows), responses=len(rows))
    save(out / (tag + ".json"), meta)
    print("done", tag, f"decode TPS {meta['tps']:.4f} accepted {accepted}/{drafts}")
    return rows, meta


def measure_lfm(work, out, job, prompts):
    """Retry infrastructure failures at the whole-cell boundary, never token mismatches."""
    if not __debug__:
        raise RuntimeError("Enable assertions for LFM timing checks")
    for attempt in range(3):
        try:
            rows, meta = _cell(work, out, job, prompts, attempt)
            after = meta["after"]
            if not after["ac"] or after["pressure"] >= 4 or after["cpu_limit"] < 100:
                raise RuntimeError(f"Resource pause {after}")
            return rows, meta
        except (OSError, RuntimeError) as err:
            print("cell interrupted", job, attempt, type(err).__name__, err)
            if attempt == 2:
                raise
            time.sleep(5)
