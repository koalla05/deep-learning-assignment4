"""Read-only fold2 resume checks; this command never starts training."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ner.artifacts import latest_checkpoint, provenance, verify_bundle

RUN = "03-xlmr-large-626046ae0a7c-lr1e-05-fold2"
REFERENCE = ROOT / "transformers/results/2026-11-29/recovery"
RECOVERY_FILES = {
    "config.json",
    "model.safetensors",
    "observations.json",
    "optimizer.pt",
    "rng_state.pth",
    "scaler.pt",
    "scheduler.pt",
    "tokenizer.json",
    "tokenizer_config.json",
    "trainer_state.json",
    "training_args.bin",
}


def inspect(runs_root, protected_checkpoint, current):
    """Validate persisted recovery identity against a supplied runtime inventory."""
    runs_root = Path(runs_root)
    run = runs_root / RUN
    config = json.loads((run / "config.json").read_text())
    previous = json.loads((run / "provenance.json").read_text())
    original_config = json.loads((REFERENCE / "fold2-config.json").read_text())
    original_provenance = json.loads((REFERENCE / "fold2-provenance.json").read_text())
    if config != original_config or previous != original_provenance:
        raise ValueError("Saved recipe or provenance differs from independent audit")
    if (
        config["name"] != RUN
        or config["fold"] != 2
        or config["model"] != "FacebookAI/xlm-roberta-large"
        or config["revision"] != previous["model_revision"]
        or config["epochs"] != 2
        or config["stage2_epochs"] != 4
    ):
        raise ValueError("Unexpected fold2 experiment identity")
    if (run / "complete.json").exists():
        raise ValueError("Fold2 is already complete; do not resume it")
    expected = run / "work/stage-1/checkpoints/checkpoint-1500"
    selected = latest_checkpoint(expected.parent)
    if selected is None or Path(selected).resolve() != expected.resolve():
        raise ValueError(f"Expected verified checkpoint-1500, selected {selected}")
    manifest = json.loads((expected / "complete.json").read_text())
    if set(manifest["files"]) != RECOVERY_FILES:
        raise ValueError("Checkpoint does not contain all required recovery state")
    state = json.loads((expected / "trainer_state.json").read_text())
    if state["global_step"] != 1500 or state["max_steps"] != 2642:
        raise ValueError("Unexpected recovery step or scheduled total")
    errors = [
        f"Runtime {key} differs from original"
        for key in ("inputs", "source", "packages", "python")
        if previous[key] != current[key]
    ]
    if current["precision"] != previous["precision"]:
        errors.append("Resolved precision differs from original")
    if current["cuda_devices"] != 1:
        errors.append("Select exactly one CUDA GPU with CUDA_VISIBLE_DEVICES=0")
    if current["local_free_gib"] < 25:
        errors.append("Less than 25 GiB of VM-local scratch space")
    if protected_checkpoint is None:
        errors.append("Independent protected checkpoint has not been supplied")
    else:
        protected = Path(protected_checkpoint).resolve()
        if protected.is_relative_to((run / "work").resolve()):
            raise ValueError(
                "Protected checkpoint must be outside rotating work directory"
            )
        verify_bundle(protected)
        if json.loads((protected / "complete.json").read_text()) != manifest:
            raise ValueError(
                "Protected checkpoint differs from selected recovery point"
            )
    return {
        "run": RUN,
        "checkpoint": str(expected),
        "global_step": state["global_step"],
        "max_steps": state["max_steps"],
        "remaining_stage1_steps": state["max_steps"] - state["global_step"],
        "stage2_epochs": config["stage2_epochs"],
        "runtime": current,
        "errors": errors,
        "read_only_checks_passed": not errors,
        "training_started": False,
        "external_launch_gates": [
            "Verify actual Drive storage quota and preserve the checkpoint independently",
            "Verify exclusive Drive writer and W&B access to the original run identity",
            "Reconstruct exact tokenized counts and pass the existing disposable memory preflight",
            "Pass focused stage1 continuation tests before approving model updates",
            "Obtain explicit training execution approval",
        ],
    }


def runtime_inventory(expected_precision):
    import torch

    from ner.runtime import resolved_precision

    identity = provenance()
    identity.update(
        precision=resolved_precision(expected_precision)
        if torch.cuda.is_available()
        else "fp32",
        cuda_devices=torch.cuda.device_count(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        local_free_gib=shutil.disk_usage(
            "/content" if Path("/content").exists() else ROOT
        ).free
        / 2**30,
    )
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--protected-checkpoint", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads((args.runs_root / RUN / "provenance.json").read_text())
    report = inspect(
        args.runs_root,
        args.protected_checkpoint,
        runtime_inventory(previous["precision"]),
    )
    with args.report.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: report[key] for key in ("errors", "read_only_checks_passed")},
            indent=2,
        )
    )
    raise SystemExit(0 if report["read_only_checks_passed"] else 1)
