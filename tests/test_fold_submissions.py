"""Tiny saved-prediction fixtures exercise the notebook's preparation interface."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ensembling.folds import DECODING, PRESETS, SPLITS, prepare, verify_candidate


class FoldSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshots = self.root / "snapshots"
        self.official = pd.DataFrame({"text_id": [2, 1], "text": ["Lviv", "Kyiv"]})
        self.posts = pd.DataFrame(
            {
                "text_id": [1, 2],
                "text": ["Kyiv", "Lviv"],
                "locations": [["Kyiv"], ["Lviv"]],
                "half": ["A", "B"],
            }
        )
        self.gold = pd.DataFrame({"text": ["Kyiv"], "locations": [["Kyiv"]]})
        for fold, name in enumerate(PRESETS["mbert"].members):
            directory = self.snapshots / name
            (directory / "ensemble").mkdir(parents=True)
            config = {
                "name": name,
                "fold": fold,
                "model": PRESETS["mbert"].model,
                "learning_rate": 5e-5,
                "seed": 42,
            }
            self.write(directory / "config.json", config)
            self.write(directory / "decoding.json", DECODING)
            hashes = {
                name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                for name in ("config.json", "decoding.json")
            }
            hashes.update({"rows.json": "a" * 64, "probs.pkl": "b" * 64})
            self.write(directory / "source-complete.json", {"files": hashes})
            arrays, texts, rows = {}, {}, {}
            for split in SPLITS:
                text = "Lviv" if split == "half_B" else "Kyiv"
                texts[split] = [text]
                rows[split] = [
                    {
                        "text_id": 2 if split == "half_B" else 1,
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "locations": [text],
                    }
                ]
                arrays[f"{split}_offsets"] = np.array([[0, 4]])
                arrays[f"{split}_indptr"] = np.array([0, 1])
                arrays[f"{split}_probs"] = np.array([[0.1, 0.8, 0.1]], dtype=np.float16)
            self.arrays = arrays
            npz = directory / "ensemble/probabilities.npz"
            np.savez_compressed(npz, **arrays)
            self.write(
                directory / "ensemble/metadata.json",
                {
                    "format_version": 1,
                    "run": name,
                    "model": config["model"],
                    "labels": ["O", "B-LOC", "I-LOC"],
                    "sets": texts,
                    "rows": rows,
                    "decoding": DECODING,
                    "source_sha256": hashes,
                    "probabilities_sha256": hashlib.sha256(
                        npz.read_bytes()
                    ).hexdigest(),
                },
            )

    def write(self, path, obj):
        path.write_text(json.dumps(obj))

    def prepare(self):
        return prepare(
            "mbert",
            self.snapshots,
            self.root / "outputs",
            official=self.official,
            test_posts=self.posts,
            gold=self.gold,
        )

    def mutate_metadata(self, change):
        path = self.snapshots / PRESETS["mbert"].members[1] / "ensemble/metadata.json"
        data = json.loads(path.read_text())
        change(data)
        self.write(path, data)

    def mutate_arrays(self, change):
        directory = self.snapshots / PRESETS["mbert"].members[1] / "ensemble"
        arrays = {k: v.copy() for k, v in self.arrays.items()}
        change(arrays)
        np.savez_compressed(directory / "probabilities.npz", **arrays)
        self.mutate_metadata(
            lambda m: m.update(
                probabilities_sha256=hashlib.sha256(
                    (directory / "probabilities.npz").read_bytes()
                ).hexdigest()
            )
        )

    def test_complete_average_official_order_and_rerun(self):
        candidate = self.prepare()
        frame = pd.read_csv(candidate.csv_path)
        self.assertEqual(list(frame.text_id), [2, 1])
        self.assertEqual(list(frame.locations), ["['Lviv']", "['Kyiv']"])
        self.assertEqual(candidate.manifest["metrics"]["gold26"]["f1"], 1)
        self.assertEqual(candidate, self.prepare())
        verify_candidate(candidate)

    def test_missing_fold_never_becomes_two_fold_average(self):
        path = self.snapshots / PRESETS["mbert"].members[2] / "ensemble/metadata.json"
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "fold-2"):
            self.prepare()

    def test_probability_checksum_damage(self):
        path = (
            self.snapshots / PRESETS["mbert"].members[1] / "ensemble/probabilities.npz"
        )
        path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.prepare()

    def test_labels_rows_and_offsets_must_match(self):
        self.mutate_metadata(lambda m: m.update(labels=["B-LOC", "O", "I-LOC"]))
        with self.assertRaisesRegex(ValueError, "label order"):
            self.prepare()
        self.mutate_metadata(lambda m: m.update(labels=["O", "B-LOC", "I-LOC"]))
        self.mutate_metadata(lambda m: m["rows"]["half_A"][0].update(text_id=99))
        with self.assertRaisesRegex(ValueError, "rows"):
            self.prepare()
        self.mutate_metadata(lambda m: m["rows"]["half_A"][0].update(text_id=1))
        self.mutate_arrays(lambda a: a["half_A_offsets"].__setitem__((0, 0), 1))
        with self.assertRaisesRegex(ValueError, "tokenize differently"):
            self.prepare()

    def test_invalid_probabilities_and_offsets(self):
        self.mutate_arrays(lambda a: a["half_A_probs"].__setitem__((0, 0), np.nan))
        with self.assertRaisesRegex(ValueError, "Invalid probabilities"):
            self.prepare()
        self.mutate_arrays(lambda a: a["half_A_offsets"].__setitem__((0, 1), 5))
        with self.assertRaisesRegex(ValueError, "Invalid token offsets"):
            self.prepare()

    def test_truncated_row_boundaries_are_rejected(self):
        self.mutate_arrays(lambda a: a.update(half_A_indptr=np.array([0, 2])))
        with self.assertRaisesRegex(ValueError, "array shape"):
            self.prepare()

    def test_source_config_changes_are_rejected(self):
        directory = self.snapshots / PRESETS["mbert"].members[1]
        config = json.loads((directory / "config.json").read_text())
        config["seed"] = 99
        self.write(directory / "config.json", config)
        with self.assertRaisesRegex(ValueError, "Source checksum"):
            self.prepare()

    def test_bad_decoder_output_cannot_be_published(self):
        with (
            patch("ensembling.folds.decode_all", return_value=[["absent"]]),
            self.assertRaisesRegex(ValueError, "substrings"),
        ):
            self.prepare()
        self.assertFalse((self.root / "outputs/mbert_cv3").exists())

    def test_candidate_changes_and_conflicting_reruns_rejected(self):
        candidate = self.prepare()
        candidate.csv_path.write_text("text_id,locations\n2,[]\n1,[]\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_candidate(candidate)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
