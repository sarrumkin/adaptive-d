"""Use the actual run writer with synthetic responses, without launching llama-server."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from evaluation.design import DSPARK_RESULTS, read, save, sha
from evaluation.engine import tps
from evaluation.humaneval.design import METHODS
from evaluation.humaneval.panel import HERE, digest, index
from evaluation.humaneval.replication import LFM_METHODS, lfm_index
from evaluation.humaneval.results import export, records, render, verify
from tests.test_humaneval import measurements


def write_run(out, lfm):
    from evaluation.humaneval.run import benchmark

    if lfm:
        model, methods, base, protocol = "LFM2.5-2.6B Q8_0", LFM_METHODS, "full", "humaneval-lfm.md"
        panel = [dict(p, input_tokens=65, ids_sha256=digest(p["id"].encode())) for p in lfm_index()]
        save(out / "lfm-panel.json", panel)
        assets = dict(panel_sha256=sha(out / "lfm-panel.json"), history_sha256=sha(HERE / "lfm-history.json"))
    else:
        model, methods, base, protocol = "Qwen3-1.7B Q8_0", METHODS, "fr32", "humaneval-qwen.md"
        panel = index()
        assets = dict(binaries=read(DSPARK_RESULTS / "data/test/provenance.json")["binaries"])
    inputs = [dict(p, block=int(p["block"])) for p in panel]
    samples = {(r["mode"], r["rep"], r["id"]): r for r in measurements(methods, panel)}

    def cell(job, prompts):
        split, rep, block, mode = job
        tag = f"{split}-p{rep}-b{block:02d}-{mode}-a0"
        rows = [dict(samples[mode, rep, p["id"]], tag=tag, split=split, block=block) for p in prompts]
        state = dict(ac=True, pressure=1, cpu_limit=100)
        meta = dict(tag=tag, before=state, after=state, responses=len(rows), tps=tps(rows))
        if lfm:
            meta["input_hashes"] = {p["id"]: p["ids_sha256"] for p in prompts}
            for row in rows:
                if row["stop"] == "eos":
                    row["tokens"][-1] = 124900
        if rows[0]["heads"]:
            (out / f"{tag}.events").write_bytes(tag.encode())
        return rows, meta

    with (patch("subprocess.check_output", return_value="Apple M1 Pro"), redirect_stdout(io.StringIO()),
          patch.dict(os.environ, ORX_RUN_ID="synthetic", ORX_COMMIT="test")):
        benchmark(out, model, methods, base, inputs, panel, assets, cell, protocol)


@unittest.skipUnless(find_spec("tokenizers"), "The run writer imports the evaluation environment")
class ExportTest(unittest.TestCase):
    def test_round_trip_and_invalid_series(self):
        from evaluation.humaneval.run import checkpoint

        with TemporaryDirectory() as tmp:
            for label, tasks, series in (("qwen", 134, 288), ("lfm", 147, 256)):
                with self.subTest(model=label):
                    source = Path(tmp) / (label + "-source")
                    source.mkdir()
                    write_run(source, label == "lfm")
                    dest = export(source, Path(tmp) / "exports")
                    self.assertEqual(dest.name, label)
                    state, result = verify(dest)
                    self.assertEqual(result["heldout"]["tasks"], tasks)
                    self.assertEqual(result["heldout"]["contrasts"][state["primary"]]["wins"], 16)
                    extra = read(dest / "additional.json")
                    self.assertEqual(extra, {k: result[k] for k in result if k in ("v2", "common")})
                    self.assertEqual(extra["common"]["tasks"], 122)
                    self.assertIn(state["model"], (dest / "README.md").read_text())
                    result["heldout"]["methods"]["round"]["mismatched_pairs"] = 1
                    self.assertIn("Adaptive-DSpark did not meet the exact AR match criterion", render(state, result))
                    with ZipFile(dest / "rounds.zip") as archive:
                        self.assertEqual(set(archive.namelist()), {p.name for p in source.glob("*.events")})
                        self.assertIsNone(archive.testzip())
                    damaged = dest / ("rounds.zip" if label == "lfm" else "README.md")
                    damaged.write_bytes(b"corrupt")
                    with self.assertRaises((AssertionError, ValueError)):
                        verify(dest)
                    path = source / "servers.jsonl.gz"
                    servers = records(path)
                    self.assertEqual(len(servers), series)
                    if label == "lfm":
                        servers[0]["input_hashes"].clear()
                    else:
                        servers[-1]["after"]["ac"] = False
                    checkpoint(path, servers)
                    with self.assertRaises((AssertionError, ValueError)):
                        verify(source)

    def test_changed_protocol_or_invalid_precheck(self):
        from evaluation.humaneval.run import checkpoint

        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            write_run(source, False)
            spec = source / "provenance.json"
            original = read(spec)
            for change in (dict(primary="full"), dict(seed=0), dict(resamples=1)):
                save(spec, {**original, **change})
                with self.subTest(change=change), self.assertRaises((AssertionError, ValueError)):
                    verify(source)
            save(spec, original)
            path = source / "check.jsonl.gz"
            checks = records(path)
            checks[0]["tokens"] = []
            checkpoint(path, checks)
            with self.assertRaises((AssertionError, ValueError)):
                verify(source)

    def test_incomplete_manifest_inconsistent_extra_panel_and_shared_stop_error(self):
        from evaluation.humaneval.run import checkpoint

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "raw"
            source.mkdir()
            write_run(source, False)
            dest = export(source, Path(tmp) / "exports")
            manifest = read(dest / "sha256.json")
            save(dest / "sha256.json", {k: v for k, v in manifest.items() if k != "rounds.zip"})
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify(dest)

            extra = dest / "additional.json"
            save(extra, {"common": {"tasks": 123}})
            save(dest / "sha256.json", {**manifest, "additional.json": sha(extra)})
            with self.assertRaises(AssertionError):
                verify(dest)

            path = source / "responses.jsonl.gz"
            rows = records(path)
            for row in rows:
                # Identical errors in every mode, even AR. Paired comparisons cannot detect this.
                if row["stop"] == "eos":
                    row["tokens"][-1] = 10
            checkpoint(path, rows)
            with self.assertRaisesRegex(ValueError, "stop"):
                verify(source)
