"""Submission safety tests use local candidates and an injected CLI, never Kaggle."""

import csv
import hashlib
import io
import json
import subprocess
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from ensembling.folds import Candidate
from ensembling.kaggle import CLI, SubmissionError, refresh, submit


def listing(rows=(), *, aliases=False):
    stream = io.StringIO()
    fields = (
        [
            "submission_id",
            "file_name",
            "message",
            "status",
            "public_score",
            "submitted_at",
        ]
        if aliases
        else ["ref", "fileName", "description", "status", "publicScore", "date"]
    )
    writer = csv.writer(stream)
    writer.writerow(fields)
    for row in rows:
        writer.writerow(
            [
                row.get(key, "")
                for key in (
                    "ref",
                    "fileName",
                    "description",
                    "status",
                    "publicScore",
                    "date",
                )
            ]
        )
    return stream.getvalue()


class FakeRunner:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.commands = []

    def __call__(self, command):
        self.commands.append(command)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(command)
        if isinstance(response, subprocess.CompletedProcess):
            return response
        return subprocess.CompletedProcess(command, 0, stdout=response, stderr="")


class KaggleSubmissionTests(unittest.TestCase):
    def setUp(self):
        # Keep even ephemeral fixtures inside the repository, not system /tmp.
        self.temporary = tempfile.TemporaryDirectory(
            dir=Path.cwd(), prefix=".kaggle-test-"
        )
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)
        payload = b"text_id,locations\n1,['Kyiv']\n"
        digest = hashlib.sha256(payload).hexdigest()
        path = directory / f"mbert_cv3_{digest[:12]}.csv"
        path.write_bytes(payload)
        (directory / "official.csv").write_text("text_id,text\n1,Kyiv\n")
        (directory / "settings.json").write_text('{"folds": [0, 1, 2]}')
        manifest = {
            "csv_filename": path.name,
            "csv_sha256": digest,
            "files": {
                name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                for name in (path.name, "official.csv", "settings.json")
            },
        }
        (directory / "candidate.json").write_text(json.dumps(manifest))
        self.candidate = Candidate(directory, "mbert", path, digest, manifest)
        self.prepared = submit(self.candidate, runner=FakeRunner([]))
        self.kaggle = directory / "kaggle"

    def remote(self, *, status="pending", score="", ref="1234"):
        return {
            "ref": ref,
            "fileName": self.prepared["fileName"],
            "description": self.prepared["description"],
            "status": status,
            "publicScore": score,
            "date": "2026-11-29 15:00:00",
        }

    def uploaded(self, *, status="pending", score=""):
        runner = FakeRunner(
            [
                listing(),
                "Successfully submitted",
                listing([self.remote(status=status, score=score)]),
            ]
        )
        return submit(self.candidate, runner=runner, explicit=True), runner

    def test_prepare_default_does_not_run_cli_or_create_upload_intent(self):
        with patch("ensembling.kaggle.subprocess.run") as run:
            result = submit(self.candidate)
        run.assert_not_called()
        self.assertEqual(result["status"], "prepared")
        self.assertNotIn("ref", result)
        self.assertFalse(self.kaggle.exists())
        self.assertIn(self.candidate.sha256, result["description"])
        self.assertIn(result["candidate_id"], result["description"])

    def test_manifest_description_is_used_without_losing_identity(self):
        self.candidate.manifest["submission_description"] = "Weighted char blend, whole-word snap"
        (self.candidate.directory / "candidate.json").write_text(
            json.dumps(self.candidate.manifest)
        )
        prepared = submit(self.candidate, runner=FakeRunner([]))
        self.assertTrue(prepared["description"].startswith("Weighted char blend, whole-word snap "))
        self.assertIn(self.candidate.sha256, prepared["description"])
        self.assertIn(prepared["candidate_id"], prepared["description"])
        self.assertNotEqual(prepared["candidate_id"], self.prepared["candidate_id"])

    def test_upload_persists_intent_before_command_and_correlates_success_without_id(
        self,
    ):
        def upload(command):
            intent = json.loads((self.kaggle / "intent.json").read_text())
            self.assertEqual(intent["sha256"], self.candidate.sha256)
            self.assertEqual(intent["status"], "upload_started")
            self.assertEqual(command[: len(CLI)], list(CLI))
            self.assertEqual(
                command[len(CLI) : len(CLI) + 3],
                ["competitions", "submit", "kse-ua-location-extraction-2026"],
            )
            self.assertNotIn("-c", command)
            self.assertIn(str(self.candidate.csv_path.resolve()), command)
            self.assertIn(self.prepared["description"], command)
            self.assertTrue((self.kaggle / "operation.lock").exists())
            return "Successfully submitted (no reference in this CLI response)"

        runner = FakeRunner([listing(), upload, listing([self.remote()])])
        receipt = submit(self.candidate, runner=runner, explicit=True)
        self.assertEqual(receipt["ref"], "1234")
        self.assertEqual(receipt["status"], "pending")
        self.assertIsNone(receipt["publicScore"])
        self.assertEqual(
            json.loads((self.kaggle / "receipt.json").read_text()), receipt
        )
        self.assertFalse((self.kaggle / "operation.lock").exists())
        self.assertEqual(
            runner.commands[0][-4:], ["--format", "csv", "--page-size", "200"]
        )

    def test_remote_duplicate_creates_receipt_without_upload(self):
        runner = FakeRunner([listing([self.remote(status="complete", score="0.8123")])])
        result = submit(self.candidate, runner=runner, explicit=True)
        self.assertEqual(result["publicScore"], "0.8123")
        self.assertEqual(len(runner.commands), 1)
        self.assertNotIn("submit", runner.commands[0])

    def test_local_duplicate_reuses_receipt_without_cli(self):
        receipt, _ = self.uploaded()
        runner = FakeRunner([])
        self.assertEqual(submit(self.candidate, runner=runner, explicit=True), receipt)
        self.assertEqual(submit(self.candidate, runner=runner), receipt)
        self.assertEqual(runner.commands, [])

    def test_filename_alone_does_not_identify_candidate(self):
        remote = {**self.remote(), "description": "someone else's candidate"}
        runner = FakeRunner([listing([remote])])
        with self.assertRaisesRegex(SubmissionError, "Conflicting remote"):
            submit(self.candidate, runner=runner, explicit=True)
        self.assertFalse((self.kaggle / "intent.json").exists())
        self.assertEqual(len(runner.commands), 1)

    def test_description_alone_does_not_reconcile_ambiguous_upload(self):
        self.upload_ambiguously()
        remote = {**self.remote(), "fileName": "solo_submission.csv"}
        runner = FakeRunner([listing([remote])])
        with self.assertRaisesRegex(SubmissionError, "No unique remote match"):
            refresh(self.candidate, runner=runner)
        self.assertFalse((self.kaggle / "receipt.json").exists())

    def test_multiple_matching_remote_rows_are_ambiguous(self):
        runner = FakeRunner([listing([self.remote(), self.remote(ref="5678")])])
        with self.assertRaisesRegex(SubmissionError, "Multiple remote"):
            submit(self.candidate, runner=runner, explicit=True)
        self.assertEqual(len(runner.commands), 1)
        self.assertFalse((self.kaggle / "intent.json").exists())

    def test_changed_candidate_files_and_manifest_are_refused_before_cli(self):
        for name in (self.candidate.csv_path.name, "settings.json", "candidate.json"):
            with self.subTest(name=name):
                path = self.candidate.directory / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                runner = FakeRunner([])
                try:
                    # Whitespace changes candidate.json without changing its
                    # parsed identity, so actually change a manifest field.
                    if name == "candidate.json":
                        manifest = {**self.candidate.manifest, "csv_sha256": "0" * 64}
                        path.write_text(json.dumps(manifest))
                    with self.assertRaises(ValueError):
                        submit(self.candidate, runner=runner, explicit=True)
                    self.assertEqual(runner.commands, [])
                finally:
                    path.write_bytes(original)

    def test_candidate_changed_during_preflight_does_not_get_uploaded(self):
        def change_candidate(command):
            self.candidate.csv_path.write_text("text_id,locations\n1,[]\n")
            return listing()

        runner = FakeRunner([change_candidate])
        with self.assertRaises(ValueError):
            submit(self.candidate, runner=runner, explicit=True)
        self.assertEqual(len(runner.commands), 1)
        self.assertFalse((self.kaggle / "intent.json").exists())

    def test_renamed_csv_is_refused_even_when_manifest_checksums_are_valid(self):
        path = self.candidate.directory / "submission.csv"
        self.candidate.csv_path.rename(path)
        manifest = {
            **self.candidate.manifest,
            "csv_filename": path.name,
            "files": {
                **{
                    key: value
                    for key, value in self.candidate.manifest["files"].items()
                    if key != self.candidate.csv_path.name
                },
                path.name: self.candidate.sha256,
            },
        }
        (self.candidate.directory / "candidate.json").write_text(json.dumps(manifest))
        renamed = replace(self.candidate, csv_path=path, manifest=manifest)
        with self.assertRaisesRegex(SubmissionError, "must be named"):
            submit(renamed, runner=FakeRunner([]), explicit=True)

    def upload_ambiguously(self):
        runner = FakeRunner([listing(), OSError("private credential output")])
        with self.assertRaisesRegex(SubmissionError, "no automatic retry"):
            submit(self.candidate, runner=runner, explicit=True)
        return runner

    def test_failed_upload_retains_safe_intent_and_never_blindly_retries(self):
        self.upload_ambiguously()
        text = (self.kaggle / "intent.json").read_text()
        intent = json.loads(text)
        self.assertEqual(intent["status"], "ambiguous")
        self.assertEqual(intent["error_type"], "CLICommandError")
        self.assertNotIn("private", text)
        self.assertNotIn("credential", text)
        runner = FakeRunner([listing()])
        with self.assertRaisesRegex(SubmissionError, "resubmission blocked"):
            submit(self.candidate, runner=runner, explicit=True)
        self.assertEqual(len(runner.commands), 1)
        self.assertEqual((self.kaggle / "intent.json").read_text(), text)

    def test_refresh_reconciles_ambiguous_upload_with_one_remote_match(self):
        self.upload_ambiguously()
        runner = FakeRunner([listing([self.remote()])])
        result = refresh(self.candidate, runner=runner)
        self.assertEqual(result["ref"], "1234")
        self.assertEqual(result["status"], "pending")
        self.assertEqual(len(runner.commands), 1)
        self.assertEqual(
            submit(self.candidate, runner=FakeRunner([]), explicit=True), result
        )

    def test_success_without_remote_match_does_not_fabricate_reference(self):
        runner = FakeRunner([listing(), "Successfully submitted", listing()])
        with self.assertRaisesRegex(SubmissionError, "outcome ambiguous"):
            submit(self.candidate, runner=runner, explicit=True)
        intent = json.loads((self.kaggle / "intent.json").read_text())
        self.assertEqual(intent["status"], "ambiguous")
        self.assertNotIn("ref", intent)
        self.assertFalse((self.kaggle / "receipt.json").exists())

    def test_pending_receipt_refreshes_to_actual_completed_score(self):
        receipt, _ = self.uploaded()
        self.assertIsNone(receipt["publicScore"])
        runner = FakeRunner(
            [
                listing(
                    [self.remote(status="SubmissionStatus.COMPLETE", score="0.82345")]
                )
            ]
        )
        complete = refresh(self.candidate, runner=runner)
        self.assertEqual(complete["ref"], receipt["ref"])
        self.assertEqual(complete["status"], "complete")
        self.assertEqual(complete["publicScore"], "0.82345")
        self.assertEqual(len(runner.commands), 1)
        self.assertEqual(
            json.loads((self.kaggle / "receipt.json").read_text()), complete
        )

    def test_remote_scoring_failure_is_explicit_not_a_fake_score(self):
        self.uploaded()
        result = refresh(
            self.candidate, runner=FakeRunner([listing([self.remote(status="ERROR")])])
        )
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["publicScore"])

    def test_csv_field_aliases_quoted_description_and_warning_preamble(self):
        unrelated = {
            **self.remote(),
            "ref": "5678",
            "fileName": "unrelated.csv",
            "description": 'Another, "quoted" description\nwith a newline',
        }
        runner = FakeRunner(
            [
                "CLI warning\n"
                + listing(
                    [unrelated, self.remote(status="complete", score="0.7")],
                    aliases=True,
                )
            ]
        )
        result = submit(self.candidate, runner=runner, explicit=True)
        self.assertEqual(result["ref"], "1234")
        self.assertEqual(result["publicScore"], "0.7")

    def test_failed_preflight_list_never_uploads_or_creates_intent(self):
        for output, reason in (
            ("401 credential=very-secret", "authentication"),
            ("429 token=very-secret", "rate-limit"),
            ("400 validation very-secret", "validation"),
        ):
            with self.subTest(reason=reason):
                failed = subprocess.CompletedProcess([], 1, stdout="", stderr=output)
                runner = FakeRunner([failed])
                with self.assertRaisesRegex(SubmissionError, reason) as error:
                    submit(self.candidate, runner=runner, explicit=True)
                self.assertNotIn("very-secret", str(error.exception))
                self.assertFalse((self.kaggle / "intent.json").exists())
                self.assertEqual(len(runner.commands), 1)

    def test_invalid_list_csv_is_not_treated_as_empty_submission_history(self):
        for output in (
            "",
            "Error: credentials missing",
            "ref,fileName\n1234,file.csv\n",
        ):
            with self.subTest(output=output):
                runner = FakeRunner([output])
                with self.assertRaisesRegex(SubmissionError, "not valid CSV"):
                    submit(self.candidate, runner=runner, explicit=True)
                self.assertFalse((self.kaggle / "intent.json").exists())

    def test_failed_post_upload_list_leaves_ambiguous_intent(self):
        runner = FakeRunner(
            [
                listing(),
                "Successfully submitted",
                subprocess.CompletedProcess([], 1, stdout="secret", stderr="429"),
            ]
        )
        with self.assertRaisesRegex(SubmissionError, "rate-limit"):
            submit(self.candidate, runner=runner, explicit=True)
        intent = (self.kaggle / "intent.json").read_text()
        self.assertEqual(json.loads(intent)["status"], "ambiguous")
        self.assertNotIn("secret", intent)
        self.assertFalse((self.kaggle / "receipt.json").exists())

    def test_failed_refresh_list_preserves_receipt(self):
        self.uploaded()
        original = (self.kaggle / "receipt.json").read_bytes()
        runner = FakeRunner([OSError("secret")])
        with self.assertRaises(SubmissionError):
            refresh(self.candidate, runner=runner)
        self.assertEqual((self.kaggle / "receipt.json").read_bytes(), original)
        self.assertEqual(len(runner.commands), 1)

    def test_unmatched_or_changed_reference_refresh_preserves_receipt(self):
        self.uploaded()
        original = (self.kaggle / "receipt.json").read_bytes()
        for output in (listing(), listing([self.remote(ref="9999")])):
            with self.subTest(output=output):
                with self.assertRaises(SubmissionError):
                    refresh(self.candidate, runner=FakeRunner([output]))
                self.assertEqual((self.kaggle / "receipt.json").read_bytes(), original)

    def test_local_record_identity_conflict_blocks_upload(self):
        self.uploaded()
        receipt = json.loads((self.kaggle / "receipt.json").read_text())
        receipt["sha256"] = "0" * 64
        (self.kaggle / "receipt.json").write_text(json.dumps(receipt))
        runner = FakeRunner([])
        with self.assertRaisesRegex(SubmissionError, "different candidate"):
            submit(self.candidate, runner=runner, explicit=True)
        self.assertEqual(runner.commands, [])

    def test_concurrent_callers_cannot_both_upload(self):
        entered = threading.Event()
        release = threading.Event()

        def preflight(command):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test thread was not released")
            return listing()

        runner = FakeRunner(
            [preflight, "Successfully submitted", listing([self.remote()])]
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(submit, self.candidate, runner=runner, explicit=True)
            try:
                self.assertTrue(entered.wait(5))
                second_runner = FakeRunner([])
                with self.assertRaisesRegex(SubmissionError, "operation locked"):
                    submit(self.candidate, runner=second_runner, explicit=True)
                self.assertEqual(second_runner.commands, [])
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5)["ref"], "1234")
        self.assertEqual(sum("submit" in command for command in runner.commands), 1)

    def test_refresh_requires_a_local_intent_or_receipt(self):
        runner = FakeRunner([])
        with self.assertRaisesRegex(SubmissionError, "No local upload"):
            refresh(self.candidate, runner=runner)
        self.assertEqual(runner.commands, [])


if __name__ == "__main__":
    unittest.main()
