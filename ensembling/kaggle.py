"""Explicit, rerun-safe Kaggle submission of immutable CV3 candidates.

Preparation never invokes the CLI. An upload intent survives ambiguous failures;
only a uniquely correlated remote submission can turn that intent into a receipt.
The CLI cannot provide atomic exactly-once delivery, so an unmatched intent blocks
resubmission rather than risking a second upload. Refresh performs one list call.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from .folds import Candidate, verify_candidate

DEFAULT_COMPETITION = "kse-ua-location-extraction-2026"
CLI = ("uvx", "--offline", "--from", "kaggle", "--with", "six", "kaggle")
Runner = Callable[[list[str]], subprocess.CompletedProcess[str]]


class SubmissionResult(TypedDict, total=False):
    competition: str
    candidate_id: str
    sha256: str
    fileName: str
    description: str
    ref: str
    status: str
    publicScore: str | None
    date: str | None
    error_type: str


class SubmissionError(RuntimeError):
    """A safe-to-display submission failure (never includes CLI output)."""


class _CommandError(SubmissionError):
    pass


def _default_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=180
    )


def _run(runner: Runner, arguments: list[str]) -> str:
    try:
        result = runner([*CLI, *arguments])
    except (OSError, subprocess.SubprocessError):
        raise _CommandError(
            "Kaggle command could not run; no automatic retry."
        ) from None
    if result.returncode:
        # Inspect output only in memory. Never put raw output into an exception,
        # intent, receipt or notebook: authentication errors may contain secrets.
        output = f"{result.stdout or ''}\n{result.stderr or ''}".lower()
        if any(
            word in output
            for word in ("unauthorized", "401", "credential", "authentication", "403")
        ):
            reason = "authentication/authorization"
        elif any(word in output for word in ("429", "rate limit", "too many requests")):
            reason = "rate-limit"
        elif any(word in output for word in ("validation", "400", "invalid", "422")):
            reason = "validation"
        else:
            reason = "CLI/network"
        raise _CommandError(f"Kaggle {reason} failure; no automatic retry.")
    return result.stdout or ""


def _identity(candidate: Candidate, competition: str) -> SubmissionResult:
    verify_candidate(candidate)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", competition):
        raise SubmissionError("Invalid competition identifier.")
    if not re.fullmatch(r"[0-9a-f]{64}", candidate.sha256):
        raise SubmissionError("Candidate checksum must be a full SHA256.")
    label = candidate.manifest.get("label", "cv3")
    prefix = f"{candidate.model_key}_{label}_"
    name = candidate.csv_path.name
    suffix = name.removeprefix(prefix).removesuffix(".csv")
    if (
        not name.startswith(prefix)
        or not name.endswith(".csv")
        or len(suffix) < 8
        or not candidate.sha256.startswith(suffix)
    ):
        raise SubmissionError(
            f"Candidate CSV must be named <model>_{label}_<hashprefix>.csv."
        )
    if candidate.csv_path.resolve().parent != candidate.directory.resolve():
        raise SubmissionError("Candidate CSV must be inside the candidate directory.")
    payload = json.dumps(
        {
            "model_key": candidate.model_key,
            "sha256": candidate.sha256,
            "manifest": candidate.manifest,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    identity = hashlib.sha256(payload.encode()).hexdigest()
    description = candidate.manifest.get(
        "submission_description", f"{candidate.model_key} {label.upper()}"
    )
    if not isinstance(description, str) or not description.strip():
        raise SubmissionError("Submission description must be nonempty text.")
    return {
        "competition": competition,
        "candidate_id": identity,
        "sha256": candidate.sha256,
        "fileName": name,
        "description": f"{description} sha256={candidate.sha256} candidate={identity}",
        "status": "prepared",
        "publicScore": None,
    }


@contextmanager
def _locked(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "operation.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise SubmissionError(
            "Kaggle operation locked; another caller or interrupted operation needs reconciliation."
        ) from None
    try:
        os.close(descriptor)
        yield
    finally:
        lock.unlink()


def _write(path: Path, record: SubmissionResult) -> None:
    staging = path.with_suffix(".json.pending")
    descriptor = os.open(staging, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    staging.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read(path: Path, expected: SubmissionResult) -> SubmissionResult | None:
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
        if not isinstance(record, dict):
            raise TypeError
        for key in ("competition", "candidate_id", "sha256", "fileName", "description"):
            if record.get(key) != expected[key]:
                raise ValueError
        if path.name == "receipt.json" and not re.fullmatch(
            r"\d+", str(record.get("ref", ""))
        ):
            raise ValueError
        return record
    except (ValueError, OSError, TypeError):
        raise SubmissionError(
            "Existing Kaggle record is damaged or belongs to a different candidate."
        ) from None


_ALIASES = {
    "ref": "ref",
    "id": "ref",
    "submissionid": "ref",
    "submissionref": "ref",
    "filename": "fileName",
    "file": "fileName",
    "description": "description",
    "message": "description",
    "status": "status",
    "publicscore": "publicScore",
    "date": "date",
    "submittedat": "date",
}


def _header(value: str) -> str:
    return re.sub(r"[\s_-]", "", value.lstrip("\ufeff")).lower()


def _list(candidate: SubmissionResult, runner: Runner) -> list[SubmissionResult]:
    output = _run(
        runner,
        [
            "competitions",
            "submissions",
            candidate["competition"],
            "--format",
            "csv",
            "--page-size",
            "200",
        ],
    )
    try:
        # CLI warnings can precede the CSV. Find the actual header, not a guessed
        # positional table format; names differ across Kaggle CLI releases.
        lines = output.splitlines(keepends=True)
        start = next(
            index
            for index, line in enumerate(lines)
            if {"ref", "fileName", "description", "status"}.issubset(
                {_ALIASES.get(_header(field)) for field in next(csv.reader([line]))}
            )
        )
        rows = csv.DictReader(io.StringIO("".join(lines[start:])))
        submissions: list[SubmissionResult] = []
        for row in rows:
            if None in row:
                raise ValueError
            normalized = {
                _ALIASES.get(_header(key), key): value for key, value in row.items()
            }
            if any(
                normalized.get(key) is None
                for key in ("ref", "fileName", "description", "status")
            ):
                raise ValueError
            submissions.append(normalized)
        return submissions
    except (ValueError, StopIteration, csv.Error, TypeError):
        raise SubmissionError(
            "Kaggle submission listing is not valid CSV; no upload attempted."
        ) from None


def _match(
    rows: list[SubmissionResult], expected: SubmissionResult
) -> SubmissionResult | None:
    same_name = [row for row in rows if row["fileName"] == expected["fileName"]]
    if any(row["description"] != expected["description"] for row in same_name):
        raise SubmissionError(
            "Conflicting remote submission uses the candidate filename."
        )
    if len(same_name) > 1:
        raise SubmissionError(
            "Multiple remote submissions match this candidate; reconciliation is ambiguous."
        )
    return same_name[0] if same_name else None


def _receipt(expected: SubmissionResult, remote: SubmissionResult) -> SubmissionResult:
    ref = str(remote["ref"]).strip()
    if not re.fullmatch(r"\d+", ref):
        raise SubmissionError("Remote submission has no valid numeric reference.")
    status = remote["status"].strip().rsplit(".", 1)[-1].lower()
    if status not in {
        "pending",
        "complete",
        "error",
        "failed",
        "cancelled",
        "running",
        "queued",
    }:
        status = "unknown"
    score = remote.get("publicScore")
    if score is not None:
        score = score.strip()
        if score.lower() in {"", "none", "null", "nan", "n/a"}:
            score = None
        else:
            try:
                if not math.isfinite(float(score)):
                    raise ValueError
            except ValueError:
                raise SubmissionError(
                    "Remote public score is invalid; no score recorded."
                ) from None
    date = remote.get("date")
    if date is not None and not re.fullmatch(r"[\dTtZz: .+/-]*", date):
        date = None
    return {
        **expected,
        "ref": ref,
        "status": status,
        "publicScore": score,
        "date": date,
    }


def _record_match(
    directory: Path, expected: SubmissionResult, remote: SubmissionResult
) -> SubmissionResult:
    receipt = _receipt(expected, remote)
    _write(directory / "receipt.json", receipt)
    return receipt


def submit(
    candidate: Candidate,
    *,
    competition: str = DEFAULT_COMPETITION,
    runner: Runner = _default_runner,
    explicit: bool = False,
) -> SubmissionResult:
    """Prepare by default; upload only with ``explicit=True``.

    A valid local receipt is reused without a CLI call. Use :func:`refresh` for
    the current remote score. An unmatched prior intent always blocks upload,
    including one whose original upload failed or returned no reference.
    """
    expected = _identity(candidate, competition)
    directory = candidate.directory / "kaggle"
    if not explicit:
        return (
            _read(directory / "receipt.json", expected)
            or _read(directory / "intent.json", expected)
            or expected
        )
    with _locked(directory):
        receipt = _read(directory / "receipt.json", expected)
        if receipt is not None:
            return receipt
        intent = _read(directory / "intent.json", expected)
        remote = _match(_list(expected, runner), expected)
        if remote is not None:
            return _record_match(directory, expected, remote)
        if intent is not None:
            raise SubmissionError(
                "Existing upload intent has no unique remote match; resubmission blocked. Use refresh."
            )
        # Reverify after the preflight remote call, before persisting an intent
        # and letting the CLI read the CSV.
        if _identity(candidate, competition) != expected:
            raise SubmissionError("Candidate changed during submission preparation.")
        intent = {**expected, "status": "upload_started"}
        _write(directory / "intent.json", intent)
        try:
            _run(
                runner,
                [
                    "competitions",
                    "submit",
                    competition,
                    "-f",
                    str(candidate.csv_path.resolve()),
                    "-m",
                    expected["description"],
                ],
            )
            # CLI success text commonly contains no ID. Always correlate the
            # listing rather than trusting text or inventing a reference.
            remote = _match(_list(expected, runner), expected)
            if remote is None:
                raise SubmissionError(
                    "Upload outcome ambiguous: no remote match yet. Use refresh; do not retry."
                )
            return _record_match(directory, expected, remote)
        except (SubmissionError, OSError, ValueError) as error:
            _write(
                directory / "intent.json",
                {
                    **intent,
                    "status": "ambiguous",
                    "error_type": (
                        "CLICommandError"
                        if isinstance(error, _CommandError)
                        else "SubmissionError"
                    ),
                },
            )
            if isinstance(error, SubmissionError):
                raise
            raise SubmissionError(
                "Upload outcome ambiguous; use refresh, not resubmission."
            ) from None


def refresh(
    candidate: Candidate,
    *,
    competition: str = DEFAULT_COMPETITION,
    runner: Runner = _default_runner,
) -> SubmissionResult:
    """Reconcile an intent or refresh a receipt with exactly one listing call.

    An absent remote match leaves a receipt intact and blocks any resubmission.
    Pending/failed scoring is returned explicitly, with no fabricated score.
    """
    expected = _identity(candidate, competition)
    directory = candidate.directory / "kaggle"
    with _locked(directory):
        receipt = _read(directory / "receipt.json", expected)
        intent = _read(directory / "intent.json", expected)
        if receipt is None and intent is None:
            raise SubmissionError(
                "No local upload intent or receipt exists to refresh."
            )
        remote = _match(_list(expected, runner), expected)
        if remote is None:
            raise SubmissionError(
                "No unique remote match found; existing record retained and resubmission blocked."
            )
        if receipt is not None and remote["ref"].strip() != receipt["ref"]:
            raise SubmissionError(
                "Remote reference conflicts with the retained receipt."
            )
        return _record_match(directory, expected, remote)
