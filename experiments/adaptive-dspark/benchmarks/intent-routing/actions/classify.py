"""One ORX condition of the portable action-classifier comparison."""
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

from rules import LABELS, head_for, predict as rules

ROOT = Path(__file__).resolve().parent
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
EXPERIMENT = "becfa77c-491f-4d44-8251-1915b29e041e"
HEADROOM = "c71d9c8f-45ae-4387-9518-1a1a14e0c3d5"


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def event(**kw):
    print("::orx:: " + json.dumps(kw), flush=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def power():
    return subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]


def data():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    result = {}
    for split, expected in manifest["sha256"].items():
        path = ROOT / (split + ".json")
        assert sha(path) == expected
        result[split] = json.loads(path.read_bytes())
        assert len(result[split]) == manifest["counts"][split]
    assert sha(ROOT / "rules.py") == manifest["source_sha256"]["rules.py"]
    return result


@contextlib.contextmanager
def exclusive_cpu(workspace):
    event(phase="stand")
    while True:
        res = subprocess.run(["orx", "exp", "status", EXPERIMENT, "--run", HEADROOM, "--json"],
                             capture_output=True, text=True)
        if res.returncode == 0:
            try:
                status = json.loads(res.stdout)
                if status["runId"] == HEADROOM and status["status"] in {
                        "done", "completed", "failed", "cancelled", "canceled", "stopped"}:
                    break
            except (ValueError, KeyError):
                pass
        time.sleep(20)
    # Sibling ORX tasks use the same physical CPU. An OS lock is released on process exit.
    with (workspace / "tmp/intent-actions-cpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while "'AC Power'" not in power():
            time.sleep(10)
        yield


def neural(mode, train, out):
    import torch
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sentence_transformers import SentenceTransformer, losses
    from setfit import SetFitModel, Trainer, TrainingArguments
    from transformers import TrainerCallback, set_seed

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    set_seed(42)
    cache = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots" / REVISION
    assert sha(cache / "model.safetensors") == "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b"
    device = "mps" if mode == "setfit" and torch.backends.mps.is_available() else "cpu"
    body = SentenceTransformer(str(cache), device=device, local_files_only=True)
    body.max_seq_length = 128
    assert body[1].pooling_mode_mean_tokens and body.get_sentence_embedding_dimension() == 384
    head = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000, random_state=42)
    model = SetFitModel(model_body=body, model_head=head, normalize_embeddings=True)
    texts = [r["prompt"] for r in train]
    labels = [r["action"] for r in train]
    if mode == "setfit":
        from datasets import Dataset

        class Progress(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == 1 or state.global_step % 10 == 0:
                    event(phase="fit", step=state.global_step, of=state.max_steps, unit="steps")

        args = TrainingArguments(output_dir=str(out / "training"), batch_size=16, num_epochs=1,
            num_iterations=10, body_learning_rate=2e-5, loss=losses.CosineSimilarityLoss, seed=42, max_length=128,
            save_strategy="no", eval_strategy="no", logging_steps=25, report_to="none",
            show_progress_bar=False)
        trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_dict({"text":texts,"label":labels}),
                          callbacks=[Progress()])
        print("TRAIN", str(trainer.st_trainer.args.device), args.to_dict(), flush=True)
        trainer.train_embeddings(texts, labels)
        body.save_pretrained(str(out / "encoder"), create_model_card=False)
        print("TRAINED_ENCODER", sha(out / "encoder/model.safetensors"), flush=True)
    body.to("cpu")
    body.eval()
    embeddings = model.encode(texts, batch_size=16, show_progress_bar=False)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
    head.fit(embeddings, labels)
    dump(out / "linear.json", dict(classes=head.classes_.tolist(),coef=head.coef_.tolist(),
                                   intercept=head.intercept_.tolist(),revision=REVISION))
    def predict(text):
        return str(head.predict(model.encode([text], batch_size=1, show_progress_bar=False))[0])
    def num_tokens(text):
        return len(body.tokenizer.encode(text, add_special_tokens=True, truncation=False))
    return predict, num_tokens


def accuracy_rows(predict, count_tokens, sets, out, mode):
    event(phase="classify",step=0,of=324,unit="requests")
    rows = []
    for split in ("dev", "test", "boundary", "public"):
        for item in sets[split]:
            text = item["prompt"]
            pred = predict(text)
            n = count_tokens(text) if count_tokens is not None else None
            row = {k:v for k,v in item.items() if k != "prompt"}
            row.update(split=split, pred=pred, tokens_before_truncation=n)
            if split == "boundary" and mode in ("rules","frozen","setfit"):
                row["head"] = head_for(text, pred)
            rows.append(row)
        event(phase="classify",step=len(rows),of=324,unit="requests")
    dump(out / "predictions.json", rows)
    return rows


def latency(predict, items, rows, out):
    expected = {r["id"]:r["pred"] for r in rows if r["split"]=="public"}
    attempt = 0
    while True:
        while "'AC Power'" not in power():
            time.sleep(10)
        attempt += 1
        predict("Describe a bicycle.")
        ms = {r["id"]:[] for r in items}
        count = 0
        for rep in range(3):
            for item in items:
                if "'AC Power'" not in power():
                    break
                t0 = time.perf_counter_ns()
                pred = predict(item["prompt"])
                elapsed = (time.perf_counter_ns() - t0) / 1e6
                if "'AC Power'" not in power():
                    break
                assert pred == expected[item["id"]]
                ms[item["id"]].append(elapsed)
                count += 1
                if count % 12 == 0:
                    event(phase="latency",step=count,of=180,unit="requests")
            if count != (rep + 1) * len(items):
                break
        if count == 180:
            dump(out / "latency.json", ms)
            return ms
        dump(out / f"power-interrupted-{attempt}.json", ms)


def main():
    workspace = Path((ROOT/"workspace.txt").read_text().strip())
    mode = (ROOT/"mode.txt").read_text().strip()
    out = Path.cwd()/"evidence"
    out.mkdir(exist_ok=False)
    sets = data()
    hardware = subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    assert hardware == "Apple M1 Pro"
    env = dict(mode=mode, hardware=hardware,threads=4,inter_op_threads=1,seed=42,python=platform.python_version(),
               packages={k:importlib.metadata.version(k) for k in ("torch","setfit","transformers","datasets",
                         "sentence-transformers","scikit-learn","numpy","pyarrow","onnxruntime","tokenizers")},
               revision=REVISION,power_at_entry=power())
    dump(out/"environment.json", env)
    print("CONFIG",json.dumps(env),flush=True)
    with exclusive_cpu(workspace):
        event(phase="fit")
        if mode in ("frozen","setfit"):
            predict, count_tokens = neural(mode, sets["train"], out)
        elif mode == "rules":
            predict, count_tokens = rules, None
        elif mode in ("legacy-rules","s1","nli"):
            from screen import load_model
            old = "rules" if mode == "legacy-rules" else mode
            assets = workspace/"tmp/intent-assets"
            if old != "rules":
                model = json.loads((ROOT/"models.json").read_bytes())[old]
                for filename, (_, expected) in model["files"].items():
                    assert sha(assets/old/filename) == expected
            predict, count_tokens = load_model(old, assets), None
        else:
            raise ValueError(mode)
        predictions = accuracy_rows(predict, count_tokens, sets, out, mode)
        event(phase="latency",step=0,of=180,unit="requests")
        ms = latency(predict,sets["public"],predictions,out)
    import numpy as np
    coarse = lambda x: x if x in ("code","math") else "other"
    from sklearn.metrics import f1_score
    closed = [v for v in predictions if v["split"]=="test"]
    public = [v for v in predictions if v["split"]=="public"]
    metrics = dict(public_f1=float(f1_score([coarse(v["action"]) for v in public],
                   [coarse(v["pred"]) for v in public],labels=["code","math","other"],average="macro")),
                   p95_ms=float(np.percentile([statistics.median(v) for v in ms.values()],95)))
    if mode in ("rules","frozen","setfit"):
        metrics["macro_f1"] = float(f1_score([v["action"] for v in closed],[v["pred"] for v in closed],
                                             labels=list(LABELS),average="macro"))
    dump(out/"summary.json",metrics)
    print("RESULT", json.dumps(metrics),flush=True)
    event(phase="latency",step=180,of=180,m=metrics)


if __name__=="__main__":
    main()
