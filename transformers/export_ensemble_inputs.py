"""Extract target-post probabilities from a trusted, completed training bundle."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


SETS = ("half_A", "half_B", "gold26")


def export_inputs(source, destination, manifest_path=None):
    """Write lossless, pickle-free arrays and row metadata for later ensembling.

    Only use this on our own saved training outputs: the source probabilities
    are a pickle. The exported NPZ loads with allow_pickle=False.
    """
    source, destination = Path(source), Path(destination)
    manifest_path = Path(manifest_path) if manifest_path else source / "complete.json"
    manifest = json.loads(manifest_path.read_text())
    hashes = {}
    for name in ("probs.pkl", "rows.json", "decoding.json", "config.json"):
        digest = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if digest != manifest["files"][name]:
            raise ValueError(f"Source checksum mismatch: {source / name}")
        hashes[name] = digest
    with (source / "probs.pkl").open("rb") as stream:
        saved = pickle.load(stream)
    rows = json.loads((source / "rows.json").read_text())
    config = json.loads((source / "config.json").read_text())
    arrays = {}
    for split in SETS:
        texts, predictions = saved["sets"][split], saved["probs"][split]
        if saved["rows"][split] != rows[split] or len(texts) != len(predictions):
            raise ValueError(f"Source row mismatch: {split}")
        if len(texts) != len(rows[split]):
            raise ValueError(f"Source text count mismatch: {split}")
        offsets, probabilities, boundaries = [], [], [0]
        for text, (offset, probability), row in zip(texts, predictions, rows[split]):
            offset, probability = np.asarray(offset), np.asarray(probability)
            if offset.shape != (len(probability), 2):
                raise ValueError(f"Token offsets differ from probabilities: {split}")
            if probability.shape != (len(offset), len(saved["labels"])):
                raise ValueError(f"Probability label shape mismatch: {split}")
            if not np.isfinite(probability).all():
                raise ValueError(f"Non-finite probabilities: {split}")
            if row["text_sha256"] != hashlib.sha256(text.encode()).hexdigest():
                raise ValueError(f"Text identity mismatch: {split}")
            offsets.append(offset.astype(np.int64))
            probabilities.append(probability)
            boundaries.append(boundaries[-1] + len(offset))
        arrays[f"{split}_offsets"] = np.concatenate(offsets)
        arrays[f"{split}_probs"] = np.concatenate(probabilities)
        arrays[f"{split}_indptr"] = np.asarray(boundaries, dtype=np.int64)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "probabilities.npz"
    if path.exists() or (destination / "metadata.json").exists():
        raise FileExistsError(f"Refusing to replace ensemble inputs: {destination}")
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as restored:
        for key, expected in arrays.items():
            if not np.array_equal(restored[key], expected):
                raise ValueError(f"Export round-trip mismatch: {key}")
    metadata = {
        "format_version": 1,
        "run": config["name"],
        "model": saved["model"],
        "labels": saved["labels"],
        "sets": {key: saved["sets"][key] for key in SETS},
        "rows": {key: rows[key] for key in SETS},
        "decoding": json.loads((source / "decoding.json").read_text()),
        "source_sha256": hashes,
        "probabilities_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (destination / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    export_inputs(args.source, args.destination, args.manifest)
