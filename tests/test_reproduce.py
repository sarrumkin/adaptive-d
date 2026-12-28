"""Small filesystem fixtures test study recovery without running inference."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.design import save
from evaluation.reproduce import export_stage, reproduce


class ReproduceTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        (self.work / "inputs").mkdir()
        (self.work / "inputs/panel.tsv").write_text("index\n")

    @staticmethod
    def write_run(work, path, name, disagreements=0):
        raw = work / "runs" / name
        raw.mkdir(parents=True)
        save(raw / "stage.json", dict(stage="verify", requests=1))
        save(raw / "provenance.json", dict(binaries={}))
        save(raw / "summary.json", dict(planned=1, completed=1))
        save(raw / "verification.json", dict(cpu_mismatches=disagreements))
        tag = "dev-p0-b00-ar-a1"
        (raw / "responses.jsonl").write_text(json.dumps(dict(tag=tag)) + "\n")
        for t in (tag, "dev-p0-b00-ar-a0"):
            save(raw / f"{t}.json", dict(tag=t, responses=1))
        (raw / "hidden.f32").write_bytes(b"activations")
        return raw

    def test_export_excludes_activations_and_marks_retried_cells(self):
        raw = self.write_run(self.work, None, "demo")
        out = self.work / "export"
        export_stage(raw, out)
        self.assertFalse((out / "hidden.f32").exists())
        with gzip.open(out / "servers.json.gz") as f:
            servers = json.load(f)
        self.assertEqual([s["included"] for s in servers], [False, True])
        (raw / "responses.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Incomplete response"):
            export_stage(raw, out)

    def test_reject_cpu_mismatches_before_teacher(self):
        def disagree(work, path, name):
            self.write_run(work, path, name, disagreements=1)

        with patch("evaluation.reproduce.execute", side_effect=disagree) as execute:
            with self.assertRaisesRegex(ValueError, "CPU/Metal"):
                reproduce(self.work, "demo", "teacher", False)
            execute.assert_called_once()
            self.assertFalse((self.work / "replications/demo/runs.json").exists())
