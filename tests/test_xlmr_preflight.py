"""Read-only XLM-R preflight refuses changed or incomplete recovery state."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from ner.artifacts import publish_bundle

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "preflight_xlmr", ROOT / "transformers/recovery/preflight_xlmr.py"
)
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runs = self.root / "runs"
        self.run = self.runs / preflight.RUN
        self.checkpoint = self.run / "work/stage-1/checkpoints/checkpoint-1500"
        self.protected = self.root / "recovery-snapshots/checkpoint-1500"
        previous = json.loads(
            (preflight.REFERENCE / "fold2-provenance.json").read_text()
        )
        self.current = {
            **previous,
            "cuda_devices": 1,
            "local_free_gib": 100,
        }
        self.checkpoint.mkdir(parents=True)
        self.protected.mkdir(parents=True)
        config = json.loads((preflight.REFERENCE / "fold2-config.json").read_text())
        (self.run / "config.json").write_text(json.dumps(config))
        (self.run / "provenance.json").write_text(json.dumps(previous))
        for directory in (self.checkpoint, self.protected):
            for name in preflight.RECOVERY_FILES:
                (directory / name).write_text("{}")
            (directory / "trainer_state.json").write_text(
                json.dumps({"global_step": 1500, "max_steps": 2642})
            )
            publish_bundle(
                directory, [directory / name for name in preflight.RECOVERY_FILES]
            )

    def test_verified_state_with_newer_partial_checkpoint_passes_read_only_checks(self):
        (self.checkpoint.parent / "checkpoint-1750").mkdir()
        report = preflight.inspect(self.runs, self.protected, self.current)
        self.assertTrue(report["read_only_checks_passed"])
        self.assertEqual(report["remaining_stage1_steps"], 1142)
        self.assertFalse(report["training_started"])
        self.assertTrue(report["external_launch_gates"])

    def test_changed_environment_and_missing_backup_are_reported(self):
        current = {
            **self.current,
            "packages": {"torch": "changed"},
            "precision": "bf16",
        }
        report = preflight.inspect(self.runs, None, current)
        self.assertFalse(report["read_only_checks_passed"])
        self.assertEqual(len(report["errors"]), 3)

    def test_checkpoint_missing_optimizer_is_rejected(self):
        (self.checkpoint / "optimizer.pt").unlink()
        publish_bundle(
            self.checkpoint,
            [
                self.checkpoint / name
                for name in preflight.RECOVERY_FILES
                if name != "optimizer.pt"
            ],
        )
        with self.assertRaisesRegex(ValueError, "required recovery"):
            preflight.inspect(self.runs, self.protected, self.current)

    def test_backup_cannot_be_inside_rotating_work(self):
        with self.assertRaisesRegex(ValueError, "outside rotating"):
            preflight.inspect(self.runs, self.checkpoint, self.current)

    def test_changed_recipe_is_rejected_before_resume_checks(self):
        config = json.loads((self.run / "config.json").read_text())
        config["learning_rate"] *= 2
        (self.run / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "independent audit"):
            preflight.inspect(self.runs, self.protected, self.current)


if __name__ == "__main__":
    unittest.main()
