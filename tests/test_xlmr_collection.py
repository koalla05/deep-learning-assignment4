"""Compact recovery collection must verify state and never copy model weights."""

import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "collect_xlmr", ROOT / "transformers/recovery/collect_xlmr.py"
)
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "drive"
        self.fold1 = self.root / "runs" / f"{collector.PREFIX}-fold1"
        self.fold1.mkdir(parents=True)
        for name in collector.METADATA:
            (self.fold1 / name).write_text("{}")
        (self.fold1 / "model").mkdir()
        (self.fold1 / "model/weights.bin").write_bytes(b"trusted weights")
        self.checkpoint = (
            self.root
            / "runs"
            / f"{collector.PREFIX}-fold2/work/stage-1/checkpoints/checkpoint-1500"
        )
        self.checkpoint.mkdir(parents=True)
        (self.checkpoint / "trainer_state.json").write_text(
            json.dumps({"global_step": 1500, "max_steps": 2642})
        )
        self.publish(self.fold1)
        self.publish(self.checkpoint)
        (self.root / "sequence").mkdir()
        (self.root / "sequence/20261128T120541401891Z.json").write_text("{}")
        self.output = Path(self.temporary.name) / "export"

    def publish(self, directory):
        files = {
            str(path.relative_to(directory)): collector.sha256(path)
            for path in directory.rglob("*")
            if path.is_file() and path.name != "complete.json"
        }
        (directory / "complete.json").write_text(json.dumps({"files": files}))

    def test_collection_verifies_weights_but_only_exports_compact_results(self):
        def exporter(source, destination):
            destination.mkdir()
            (destination / "metadata.json").write_text("{}")

        archive = collector.collect(self.root, self.output, exporter)
        with zipfile.ZipFile(archive) as bundle:
            self.assertFalse(any("weights.bin" in name for name in bundle.namelist()))
            report = json.loads(bundle.read("recovery-audit.json"))
            self.assertIn("model/weights.bin", report["fold1"]["verified_files"])
            self.assertEqual(report["fold2"]["global_step"], 1500)
        self.assertTrue((self.fold1 / "model/weights.bin").is_file())
        with self.assertRaises(FileExistsError):
            collector.collect(self.root, self.output, exporter)

    def test_corrupt_checkpoint_blocks_export(self):
        (self.checkpoint / "trainer_state.json").write_text("{}")
        exporter = Mock()
        with self.assertRaisesRegex(ValueError, "damaged"):
            collector.collect(self.root, self.output, exporter)
        exporter.assert_not_called()

    def test_manifest_cannot_escape_bundle(self):
        (self.fold1 / "complete.json").write_text(
            json.dumps({"files": {"../outside": "not-a-hash"}})
        )
        with self.assertRaisesRegex(ValueError, "escapes"):
            collector.verify(self.fold1)

    def test_export_cannot_write_inside_source_drive(self):
        output = self.root / "export"
        with self.assertRaisesRegex(ValueError, "outside the source"):
            collector.collect(self.root, output, Mock())
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
