"""Run four matched native modes in balanced order; save each generated answer."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ORDERS = [
    ("ar", "stock", "ru", "gazeta"),
    ("stock", "gazeta", "ar", "ru"),
    ("gazeta", "ru", "stock", "ar"),
    ("ru", "ar", "gazeta", "stock"),
]
PINS = {
    "server": "297054053f519c4dac79d11427b8ddb77dea9eaac4222f7c1605e7f483c3cd0c",
    "target": "36587fdf27bdfc69caf2637273679a0870ec155162161bde6fd16e8c70bdb757",
    "stock": "85a98fafdaf1328b6876fd1360d7ed69e74c6cefc14dd07fb6306e1940386c87",
    "gazeta": "e314b25df6c8830ae4a94086072531c27b0688a16736b3a67017fb1cb83b9aae",
    "ru": "a136df59a833c2d78a202fb5e0e4abf09d9126aadaa1d1976b1c17d1663de1ff",
}

def run(study, inputs, out, transport_dir):
    sys.path.insert(0, str(transport_dir))
    from transport import generate, server
    study = study.resolve()
    assets = study / "local-assets/models"
    name = "LFM2.5-2.6B-DSpark-shortlist-8192.gguf"
    paths = dict(server=study.parents[1] / "tmp/lfm-shortlist-build/bin/llama-server",
                 target=assets / "LFM2.5-2.6B-Q8_0.gguf", stock=assets / "LFM2.5-2.6B-DSpark-Q8_0.gguf",
                 gazeta=study / "weights" / name, ru=study / "weights/tatoeba-ru" / name)
    for key, path in paths.items():
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == PINS[key], (key, path)
    env = dict(platform=platform.platform(), chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
               gguf_and_server_sha256=PINS, inputs_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest())
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    panel = json.loads(inputs.read_bytes())
    warm = panel["warmup"]
    assert len(panel["test"]) == 12
    with (out / "rows.jsonl").open("x", buffering=1) as raw:
        for index, item in enumerate(panel["test"]):
            for position, mode in enumerate(ORDERS[index % 4]):
                log = out / "servers" / f"{index:02d}-{mode}.log"
                draft = paths.get(mode)
                with server(paths["server"], paths["target"], draft, log, depth=2, extra_env={"LLAMA_DSPARK_NATIVE_D2T":"0"}) as api:
                    for inp in (warm, item):
                        assert api("tokenize", dict(content=inp["text"], add_special=False, parse_special=True))["tokens"] == inp["ids"]
                    generate(api, warm["ids"], 16)
                    row = generate(api, item["ids"], 256)
                if draft:
                    startup = log.read_text()
                    assert f"loading draft model '{draft}'" in startup and "n_max=2," in startup and row["proposed"] > 0
                row.update(mode=mode, index=index, line=item["line"], position=position)
                raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{index * 4 + position + 1}/48 article={item['line']} mode={mode}", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.study, args.inputs, args.out, args.study / "scripts")
