"""Prepare fixed three-fold submissions from compact, pickle-free snapshots."""

import ast
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ner.data import REPO, load_gold_sample, load_test_posts
from ner.evaluate import score, submission
from ner.predict import average_probs, decode_all

SPLITS = ("half_A", "half_B", "gold26")
DECODING = {"threshold": 0.5, "aggregation": "token", "merge": "bio"}


@dataclass(frozen=True)
class Preset:
    prefix: str
    model: str
    learning_rate: float | None
    runs: tuple[tuple[float, int], ...] = ()
    label: str = "cv3"

    @property
    def specs(self):
        """(run name, fold, learning rate) per member; default is folds 0-2 at one LR."""
        runs = self.runs or tuple((self.learning_rate, k) for k in range(3))
        return tuple((f"{self.prefix}-lr{lr:g}-fold{k}", k, lr) for lr, k in runs)

    @property
    def members(self):
        return tuple(name for name, _, _ in self.specs)


PRESETS = {
    "mbert": Preset(
        "05-mbert-81e05d78d61e", "google-bert/bert-base-multilingual-cased", 5e-5
    ),
    "mdeberta": Preset("04-mdeberta-2b09eaff5a62", "microsoft/mdeberta-v3-base", 3e-5),
    "xlmr": Preset("03-xlmr-large-626046ae0a7c", "FacebookAI/xlm-roberta-large", 1e-5),
    "xlmr3": Preset(
        "03-xlmr-large-626046ae0a7c",
        "FacebookAI/xlm-roberta-large",
        None,
        runs=((1e-5, 0), (1e-5, 1), (2e-5, 0)),
        label="avg3",
    ),
}


@dataclass(frozen=True)
class Candidate:
    directory: Path
    model_key: str
    csv_path: Path
    sha256: str
    manifest: dict


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load(directory, preset, index):
    name, fold, learning_rate = preset.specs[index]
    metadata_path = directory / "ensemble/metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing completed fold-{fold} snapshot: {metadata_path}"
        )
    metadata = _json(metadata_path)
    config = _json(directory / "config.json")
    manifest = _json(directory / "source-complete.json")
    for source in ("config.json", "decoding.json"):
        if _hash(directory / source) != manifest["files"][source]:
            raise ValueError(f"Source checksum mismatch: {directory / source}")
    if (
        metadata["format_version"] != 1
        or config["name"] != name
        or metadata["run"] != config["name"]
        or config["fold"] != fold
        or config["learning_rate"] != learning_rate
        or metadata["model"] != preset.model
        or config["model"] != preset.model
    ):
        raise ValueError(f"Selected fold identity mismatch: {directory}")
    if metadata["labels"] != ["O", "B-LOC", "I-LOC"]:
        raise ValueError("Snapshot label order differs from O/B-LOC/I-LOC")
    if (
        metadata["decoding"] != DECODING
        or _json(directory / "decoding.json") != DECODING
    ):
        raise ValueError("Snapshot decoder differs from the fixed baseline")
    if set(metadata["source_sha256"]) != {
        "config.json",
        "decoding.json",
        "rows.json",
        "probs.pkl",
    }:
        raise ValueError("Incomplete source provenance")
    for name, digest in metadata["source_sha256"].items():
        if digest != manifest["files"][name]:
            raise ValueError(f"Source manifest reference mismatch: {name}")
    npz = directory / "ensemble/probabilities.npz"
    if _hash(npz) != metadata["probabilities_sha256"]:
        raise ValueError(f"Probability checksum mismatch: {npz}")
    outputs = {}
    with np.load(npz, allow_pickle=False) as arrays:
        for split in SPLITS:
            texts, rows = metadata["sets"][split], metadata["rows"][split]
            offsets, probs, indptr = (
                arrays[f"{split}_{k}"] for k in ("offsets", "probs", "indptr")
            )
            if (
                indptr.dtype.kind not in "iu"
                or offsets.dtype.kind not in "iu"
                or indptr.shape != (len(texts) + 1,)
                or len(texts) != len(rows)
                or indptr[0] != 0
                or indptr[-1] != len(probs)
                or np.any(np.diff(indptr) < 0)
                or offsets.shape != (len(probs), 2)
                or probs.shape != (len(offsets), 3)
                or probs.dtype.kind != "f"
            ):
                raise ValueError(f"Invalid snapshot array shape: {split}")
            if (
                not np.isfinite(probs).all()
                or np.any(probs < 0)
                or np.any(probs > 1)
                or not np.allclose(probs.astype(np.float32).sum(axis=1), 1, atol=0.002)
            ):
                raise ValueError(f"Invalid probabilities: {split}")
            outputs[split] = []
            for i, (text, row) in enumerate(zip(texts, rows)):
                if hashlib.sha256(text.encode()).hexdigest() != row["text_sha256"]:
                    raise ValueError(f"Text checksum mismatch: {split}")
                token_offsets = offsets[indptr[i] : indptr[i + 1]]
                if (
                    np.any(token_offsets < 0)
                    or np.any(token_offsets[:, 0] >= token_offsets[:, 1])
                    or np.any(token_offsets[:, 1] > len(text))
                    or np.any(token_offsets[1:, 0] < token_offsets[:-1, 0])
                ):
                    raise ValueError(f"Invalid token offsets: {split}")
                outputs[split].append((token_offsets, probs[indptr[i] : indptr[i + 1]]))
    varying = ("name", "fold") + (("learning_rate", "stage2_lr") if preset.runs else ())
    identity = {k: v for k, v in config.items() if k not in varying}
    evidence = {
        "run": metadata["run"],
        "metadata_sha256": _hash(metadata_path),
        "manifest_sha256": _hash(directory / "source-complete.json"),
        "probabilities_sha256": _hash(npz),
        "source_sha256": metadata["source_sha256"],
    }
    return metadata, outputs, identity, evidence


def _validate_csv(path, official):
    frame = pd.read_csv(path)
    if list(frame.columns) != ["text_id", "locations"]:
        raise ValueError("Submission columns must be text_id, locations")
    if (
        list(frame.text_id) != list(official.text_id)
        or frame.text_id.duplicated().any()
    ):
        raise ValueError("Submission IDs differ from official order")
    for text, value in zip(official.text, frame.locations):
        locations = ast.literal_eval(value)
        if (
            not isinstance(locations, list)
            or any(not isinstance(x, str) or not x or x not in text for x in locations)
            or len(locations) != len(set(locations))
        ):
            raise ValueError(
                "Submission locations must be unique exact text substrings"
            )


def verify_candidate(candidate: Candidate):
    """Reject changed files before reuse or upload."""
    manifest = _json(candidate.directory / "candidate.json")
    if manifest != candidate.manifest or manifest["csv_sha256"] != candidate.sha256:
        raise ValueError("Candidate identity changed")
    if candidate.csv_path != candidate.directory / manifest["csv_filename"]:
        raise ValueError("Candidate CSV path changed")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or _hash(candidate.directory / name) != digest:
            raise ValueError(f"Candidate checksum mismatch: {name}")
    if _hash(candidate.csv_path) != candidate.sha256:
        raise ValueError("Candidate CSV checksum changed")
    _validate_csv(candidate.csv_path, pd.read_csv(candidate.directory / "official.csv"))
    return manifest


def prepare(
    model_key: str,
    snapshot_root: Path,
    output_root: Path,
    *,
    official: pd.DataFrame | None = None,
    test_posts: pd.DataFrame | None = None,
    gold: pd.DataFrame | None = None,
) -> Candidate:
    """Verify all selected folds, average equally, decode once and publish immutable files.

    Optional frames supply the same evaluation seam for tiny offline tests.
    Defaults use repository evaluation labels and official test order.
    """
    preset = PRESETS[model_key]
    official = pd.read_csv(REPO / "data/test.csv") if official is None else official
    test_posts = load_test_posts() if test_posts is None else test_posts
    gold = load_gold_sample() if gold is None else gold
    if (
        official.text_id.duplicated().any()
        or test_posts.text_id.duplicated().any()
        or set(official.text_id) != set(test_posts.text_id)
        or not set(test_posts.half).issubset({"A", "B"})
    ):
        raise ValueError("Invalid official/evaluation row identity")
    by_id = test_posts.set_index("text_id")
    if list(by_id.loc[list(official.text_id)].text) != list(official.text):
        raise ValueError("Official test texts differ from evaluation texts")
    missing = [
        f"fold-{fold}: {Path(snapshot_root) / name / 'ensemble/metadata.json'}"
        for name, fold, _ in preset.specs
        if not (Path(snapshot_root) / name / "ensemble/metadata.json").exists()
    ]
    if missing:
        raise FileNotFoundError("Missing completed snapshots: " + "; ".join(missing))
    members = [
        _load(Path(snapshot_root) / name, preset, i)
        for i, name in enumerate(preset.members)
    ]
    first = members[0][0]
    for metadata, _, config, _ in members[1:]:
        if config != members[0][2]:
            raise ValueError("Fold training settings differ")
        for key in ("sets", "rows", "labels", "decoding"):
            if metadata[key] != first[key]:
                raise ValueError(f"Fold {key} differ")
    predictions, metrics, averaged = {}, {}, {}
    for split in SPLITS:
        expected = (
            gold if split == "gold26" else test_posts[test_posts.half == split[-1]]
        )
        rows = first["rows"][split]
        if (
            first["sets"][split] != list(expected.text)
            or [r["locations"] for r in rows] != list(expected.locations)
            or (
                split != "gold26"
                and [r["text_id"] for r in rows] != list(expected.text_id)
            )
        ):
            raise ValueError(f"Current evaluation rows differ: {split}")
        averaged[split] = average_probs([m[1][split] for m in members])
        predictions[split] = decode_all(
            first["sets"][split], averaged[split], **DECODING
        )
        metrics[split] = score(list(expected.locations), predictions[split])
    locations_by_id = {
        row["text_id"]: pred
        for split in ("half_A", "half_B")
        for row, pred in zip(first["rows"][split], predictions[split])
    }
    csv = submission(
        list(official.text_id), [locations_by_id[i] for i in official.text_id]
    ).to_csv(index=False)
    digest = hashlib.sha256(csv.encode()).hexdigest()
    filename = f"{model_key}_{preset.label}_{digest[:12]}.csv"
    identity = {
        "format_version": 1,
        "model_key": model_key,
        "model": preset.model,
        "members": [m[3] for m in members],
        "weights": [1 / len(members)] * len(members),
        "decoding": DECODING,
        "metrics": metrics,
        "rows": len(official),
        "csv_filename": filename,
        "csv_sha256": digest,
    }
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if preset.runs:
        identity["label"] = preset.label
    destination = output_root / f"{model_key}_{preset.label}"
    with tempfile.TemporaryDirectory(dir=output_root) as temp:
        stage = Path(temp) / "candidate"
        stage.mkdir()
        (stage / filename).write_text(csv, encoding="utf-8")
        official[["text_id", "text"]].to_csv(stage / "official.csv", index=False)
        arrays = {}
        for split, outputs in averaged.items():
            arrays[f"{split}_offsets"] = np.concatenate([o for o, _ in outputs])
            arrays[f"{split}_probs"] = np.concatenate([p for _, p in outputs])
            arrays[f"{split}_indptr"] = np.cumsum([0] + [len(o) for o, _ in outputs])
        np.savez_compressed(stage / "averaged.npz", **arrays)
        _write(stage / "metrics.json", metrics)
        identity["files"] = {p.name: _hash(p) for p in sorted(stage.iterdir())}
        _write(stage / "candidate.json", identity)
        _validate_csv(stage / filename, official)
        candidate = Candidate(
            destination, model_key, destination / filename, digest, identity
        )
        if destination.exists():
            verify_candidate(candidate)
        else:
            stage.rename(destination)
            verify_candidate(candidate)
    return candidate
