"""Collect compact XLM-R results on an authorized runtime without changing Drive."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import runpy
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path

PREFIX = "03-xlmr-large-626046ae0a7c-lr1e-05"
METADATA = (
    "config.json",
    "decoding.json",
    "grad_flow.json",
    "history.json",
    "metrics.json",
    "provenance.json",
    "submission.csv",
    "wandb.json",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "complete.json").read_text())
    if not manifest["files"]:
        raise ValueError(f"Empty completion manifest: {directory}")
    verified = {}
    for relative, expected in manifest["files"].items():
        path = directory / relative
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Manifest path escapes bundle: {relative}")
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing or damaged artifact: {path}")
        verified[relative] = {"sha256": expected, "bytes": path.stat().st_size}
        print(f"Verified {directory.name}/{relative}", flush=True)
    return verified


def collect(root, output, exporter):
    root, output = Path(root), Path(output)
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Export destination must be outside the source Drive root")
    output.mkdir(parents=True, exist_ok=False)
    fold1 = root / "runs" / f"{PREFIX}-fold1"
    checkpoint = (
        root / "runs" / f"{PREFIX}-fold2/work/stage-1/checkpoints/checkpoint-1500"
    )
    report = {
        "captured_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "fold1": {"verified_files": verify(fold1)},
        "fold2": {"checkpoint": str(checkpoint), "verified_files": verify(checkpoint)},
        "training_started": False,
    }
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != 1500 or state["max_steps"] != 2642:
        raise ValueError("Unexpected fold2 recovery position")
    report["fold2"]["global_step"] = state["global_step"]
    report["fold2"]["max_steps"] = state["max_steps"]
    snapshot = output / "runs" / fold1.name
    snapshot.mkdir(parents=True)
    for name in METADATA:
        shutil.copy2(fold1 / name, snapshot / name)
    shutil.copy2(fold1 / "complete.json", snapshot / "source-complete.json")
    exporter(fold1, snapshot / "ensemble")
    report["fold1"]["run"] = fold1.name
    report["fold1"]["metrics"] = json.loads((fold1 / "metrics.json").read_text())
    sequence = output / "sequence"
    sequence.mkdir()
    for path in sorted((root / "sequence").glob("20261128T120541401891Z*")):
        if path.is_file() and path.suffix in (".json", ".log"):
            shutil.copy2(path, sequence / path.name)
    (output / "recovery-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, str(path.relative_to(output)))
    print(f"ARCHIVE {archive} {archive.stat().st_size} {sha256(archive)}", flush=True)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exporter", type=Path, required=True)
    args = parser.parse_args()
    export = runpy.run_path(str(args.exporter))["export_inputs"]
    collect(args.root, args.output, export)
