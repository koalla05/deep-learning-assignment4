"""Focused majority, normalization, preferred surfaces and immutable publishing checks."""

import ast
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from ensembling.folds import DECODING, Candidate, _hash, _write, verify_candidate
from ensembling.kaggle import DEFAULT_COMPETITION, _identity
from ensembling.vote import FAMILIES, prepare_vote, vote_row
from ner.evaluate import submission


class VoteTests(unittest.TestCase):
    def test_majority_keeps_two_or_three_families_and_drops_singletons(self):
        self.assertEqual(
            vote_row(
                [
                    ["Київ", "Львів", "Одеса"],
                    ["Київ", "Львів", "Харків"],
                    ["Київ", "Дніпро"],
                ]
            ),
            ["Київ", "Львів"],
        )
        self.assertEqual(vote_row([[], [], []]), [])
        self.assertEqual(vote_row([["Київ", "КИЇВ"], [], []]), [])

    def test_published_normalization_preserves_quirks_and_first_surface(self):
        self.assertEqual(
            vote_row([["Київ 12", "Paris"], ["КИЇВ", "Ps"], []]),
            ["Київ 12", "Paris"],
        )

    def test_surface_and_order_prefer_xlmr_then_mbert(self):
        self.assertEqual(
            vote_row(
                [
                    ["ЛЬВІВ", "Київ"],
                    ["Одеса", "КИЇВ", "Львів"],
                    ["ОДЕСА", "Львів"],
                ]
            ),
            ["ЛЬВІВ", "Київ", "Одеса"],
        )
        with self.assertRaisesRegex(ValueError, "three"):
            vote_row([["Київ"], ["Київ"]])

    def test_preparation_official_order_adapter_identity_and_immutability(self):
        root = Path("transformers/artifacts") / f".vote-test-{uuid.uuid4().hex}"
        root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root)
        official = pd.DataFrame({"text_id": [2, 1], "text": ["Львів", "Київ"]})
        posts = pd.DataFrame(
            {
                "text_id": [1, 2],
                "text": ["Київ", "Львів"],
                "locations": [["Київ"], ["Львів"]],
                "half": ["A", "B"],
            }
        )
        gold = pd.DataFrame({"text": ["Київ"], "locations": [["Київ"]]})
        members = []
        for key, predictions in zip(
            FAMILIES, ([["Львів"], ["Київ"]], [[], ["Київ"]], [["Львів"], []])
        ):
            directory = root / key
            directory.mkdir()
            csv_path = directory / "member.csv"
            submission(list(official.text_id), predictions).to_csv(csv_path, index=False)
            official.to_csv(directory / "official.csv", index=False)
            np.savez_compressed(
                directory / "averaged.npz",
                gold26_offsets=np.array([[0, 4]]),
                gold26_probs=np.array([[0.1, 0.9, 0.0]]),
                gold26_indptr=np.array([0, 1]),
            )
            manifest = {
                "csv_filename": csv_path.name,
                "csv_sha256": _hash(csv_path),
                "decoding": DECODING,
                "files": {p.name: _hash(p) for p in sorted(directory.iterdir())},
            }
            _write(directory / "candidate.json", manifest)
            members.append(
                Candidate(directory, key, csv_path, _hash(csv_path), manifest)
            )

        def prepare():
            return prepare_vote(
                "vote3", list(reversed(members)), root / "outputs",
                official=official, test_posts=posts, gold=gold,
            )

        candidate = prepare()
        verify_candidate(candidate)
        self.assertEqual(_identity(candidate, DEFAULT_COMPETITION)["status"], "prepared")
        frame = pd.read_csv(candidate.csv_path)
        self.assertEqual(list(frame.text_id), [2, 1])
        self.assertEqual(
            [ast.literal_eval(value) for value in frame.locations],
            [["Львів"], ["Київ"]],
        )
        self.assertEqual(candidate.manifest["metrics"]["gold26"]["f1"], 1)
        self.assertEqual(candidate, prepare())
        before = candidate.csv_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Expected one candidate"):
            prepare_vote("vote3", [members[0]] * 3, root / "outputs")
        self.assertEqual(candidate.csv_path.read_bytes(), before)
        candidate.csv_path.write_text("damaged")
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare()


if __name__ == "__main__":
    unittest.main()
