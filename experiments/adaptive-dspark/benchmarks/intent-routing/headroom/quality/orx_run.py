"""ORX entry point for offline quality grading of immutable headroom generations."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

GENERATION_RUN="c71d9c8f-45ae-4387-9518-1a1a14e0c3d5"
RULES_RUN="8368bbc5-ae8e-42f0-8513-4a479bfc5beb"


def event(**fields):
    print("::orx:: "+json.dumps(fields),flush=True)


def finished(run_dir):
    """The local executor writes this receipt after its resource-using process exits."""
    receipt=run_dir/"exit.json"
    while not receipt.exists():
        time.sleep(20)
    return json.loads(receipt.read_bytes())


@contextlib.contextmanager
def docker_daemon():
    env=dict(os.environ,DOCKER_HOST="unix://"+str(Path.home()/".colima/default/docker.sock"))
    env.pop("DOCKER_CONTEXT",None)
    started=subprocess.run(["colima","status","default"],stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL).returncode!=0
    if started:
        subprocess.run(["colima","start","default","--activate=false","--save-config=false"],check=True)
    try:
        version=subprocess.check_output(["docker","version","--format","{{.Server.Version}}"],env=env,text=True).strip()
        print("DOCKER",version,"started_by_run",started,flush=True)
        yield env
    finally:
        if started:
            still_running=subprocess.run(["docker","ps","-q"],capture_output=True,env=env,text=True)
            if still_running.returncode==0 and not still_running.stdout.strip():
                subprocess.run(["colima","stop","default"],check=True)


def main():
    src=Path.cwd()
    quality=src/"quality"
    workspace=Path((src/"workspace.txt").read_text().strip())
    runs=Path.home()/".local/share/openresearch/local-runs"
    out=src/"evidence"
    out.mkdir(exist_ok=False)
    print("CONFIG",json.dumps(dict(stage="official hard-panel grading",generation_run=GENERATION_RUN,
          baseline_run=RULES_RUN,sources=json.loads((src/"sources.json").read_bytes())["evaluators"])),flush=True)
    event(phase="inputs")
    receipt=finished(runs/GENERATION_RUN)
    if receipt["code"]!=0:
        raise RuntimeError(f"Generation run ended without a complete measurement: {receipt}")
    completed=runs/GENERATION_RUN/"repo/evidence"
    assert json.loads((completed/"summary.json").read_bytes())["n"]==480
    with (completed/"rows.jsonl").open("rb") as stream:
        measured_sha=hashlib.file_digest(stream,"sha256").hexdigest()
    finished(runs/RULES_RUN)
    # Grading and classifier calls take turns using the local CPU.
    with (workspace/"tmp/intent-actions-cpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        event(phase="image")
        with docker_daemon() as env:
            fingerprint=hashlib.sha256((src/"sources.json").read_bytes())
            for name in ("Dockerfile","requirements-code.txt","requirements-math.txt","worker.py"):
                fingerprint.update((quality/name).read_bytes())
            tag="dspark-intent-grade:"+fingerprint.hexdigest()[:16]
            inspect=subprocess.run(["docker","image","inspect",tag],env=env,stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
            if inspect.returncode:
                subprocess.run([sys.executable,str(quality/"build_image.py"),
                                str(workspace/"tmp/intent-bigcodebench"),str(workspace/"tmp/intent-polymath"),
                                "--tag",tag],env=env,check=True)
            print("INPUTS",GENERATION_RUN,measured_sha,"image",tag,flush=True)
            subprocess.run(["uv","run","--offline","--isolated","--no-project","--with","duckdb==1.4.3",
                            "python","-u",str(quality/"grade.py"),str(completed/"rows.jsonl"),
                            str(src/"calibration.json"),str(workspace/"tmp/intent-protocol-inputs"),
                            str(out/"grades"),"--image",tag],env=env,check=True)
    results=json.loads((out/"grades/summary.json").read_bytes())
    assert results["n"]==480
    comparison=results["by_condition"]
    metrics=dict(python_pass_at_1=comparison["A/ar/bcb"]["correct"]/16,
                 math_ru=comparison["A/ar/ru"]["correct"]/16,math_es=comparison["A/ar/es"]["correct"]/16)
    (out/"input.json").write_text(json.dumps(dict(generation_run=GENERATION_RUN,rows_sha256=measured_sha,
        primary_quality_slice="greedy AR, pass A",image=tag),indent=2)+"\n")
    print("RESULT",json.dumps(dict(n=results["n"],unique=results["unique"],**metrics)),flush=True)
    event(phase="summary",step=1,of=1,m=metrics)


if __name__=="__main__":
    main()
