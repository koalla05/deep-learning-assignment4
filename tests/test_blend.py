"""Character projection checks for cross-tokenizer family blending."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ensembling.blend import _rows, blend, blend_row, prepare_blend
from ensembling.folds import Candidate, _hash, verify_candidate
from ensembling.snap import prepare_snap
from ner.predict import decode


class BlendTests(unittest.TestCase):
    def test_published_probabilities_support_snap_and_immutable_reuse(self):
        text = "Сирецького"
        offsets = np.array([[0, 3], [3, 10]])
        probs = np.array([[0.1, 0.8, 0.1], [1.0, 0.0, 0.0]])
        official = pd.DataFrame({"text_id": [1, 2], "text": [text, text]})
        posts = official.assign(half=["A", "B"], locations=[["Сирецького"]] * 2)
        gold = posts.iloc[:1]
        rows = {s: [(offsets, probs)] for s in ("half_A", "half_B", "gold26")}
        decoding = {"threshold": 0.5, "aggregation": "token", "merge": "bio"}
        read_csv = pd.read_csv
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix=".blend-test-") as directory:
            root = Path(directory)
            source = Candidate(root, "source", root / "source.csv", "", {})
            with (
                patch("ensembling.blend.verify_candidate",
                      side_effect=lambda c: None if c is source else verify_candidate(c)),
                patch("ensembling.blend._hash",
                      side_effect=lambda p: "fixture" if p == root / "candidate.json" else _hash(p)),
                patch("ensembling.blend.pd.read_csv",
                      side_effect=lambda p: official if str(p).endswith("data/test.csv") else read_csv(p)),
                patch("ensembling.blend.load_test_posts", return_value=posts),
                patch("ensembling.blend.load_gold_sample", return_value=gold),
                patch("ensembling.blend._rows", return_value=rows),
            ):
                member = prepare_blend("fixture", [source], [1.0], root,
                                       decoding=decoding, persist_probabilities=True)
            saved = _rows(member.directory)
            np.testing.assert_allclose(saved["half_A"][0][1], probs)
            with (
                patch("ensembling.snap.load_test_posts", return_value=posts),
                patch("ensembling.snap.load_gold_sample", return_value=gold),
            ):
                snapped = prepare_snap("snapped", member, root)
                self.assertEqual(snapped.manifest["diagnostics"]["entities_after"], 2)
                self.assertEqual(prepare_snap("snapped", member, root).sha256, snapped.sha256)

    def test_single_family_identity_and_decoding(self):
        text = "У Києві та Львові"
        offsets = np.array([[0, 1], [2, 5], [5, 7], [8, 10], [11, 15], [15, 17]])
        probs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.1, 0.8, 0.1],
                [0.2, 0.1, 0.7],
                [0.9, 0.05, 0.05],
                [0.2, 0.7, 0.1],
                [0.3, 0.1, 0.6],
            ]
        )
        projected_offsets, projected = blend([text], [[(offsets, probs)]], [1.0])[0]
        np.testing.assert_array_equal(projected_offsets, offsets)
        np.testing.assert_allclose(projected, probs, atol=1e-6)
        self.assertEqual(
            decode(text, projected_offsets, projected, aggregation="token"),
            decode(text, offsets, probs, aggregation="token"),
        )
        self.assertEqual(decode(text, offsets, probs), ["Києві", "Львові"])

    def test_different_tokenizers_character_mean(self):
        reference = np.array([[0, 3], [3, 5]])
        other = np.array([[0, 2], [2, 5]])
        first_probs = np.array([[0.2, 0.6, 0.2], [0.6, 0.1, 0.3]])
        other_probs = np.array([[0.4, 0.3, 0.3], [0.1, 0.18, 0.72]])
        _, projected = blend_row(
            "Києві", reference, [(reference, first_probs), (other, other_probs)], [0.25, 0.75]
        )
        # The second family's first reference token covers two 0.6 chars and one 0.9 char.
        place = np.array([0.25 * 0.8 + 0.75 * 0.7, 0.25 * 0.4 + 0.75 * 0.9])
        share = np.array([0.25 * 0.75 + 0.75 * 0.5, 0.25 * 0.25 + 0.75 * 0.2])
        np.testing.assert_allclose(
            projected, np.column_stack((1 - place, place * share, place * (1 - share)))
        )

    def test_missing_family_coverage_renormalizes_weights(self):
        reference = np.array([[0, 4], [5, 9]])
        probs = np.array([[0.2, 0.6, 0.2], [0.3, 0.6, 0.1]])
        other = (np.array([[0, 4]]), np.array([[0.6, 0.1, 0.3]]))
        _, projected = blend_row("Київ Львів", reference, [(reference, probs), other], [0.2, 0.8])
        np.testing.assert_allclose(projected[1], probs[1])
        self.assertAlmostEqual(projected[0, 1:].sum(), 0.2 * 0.8 + 0.8 * 0.4)

    def test_spaces_and_emoji_are_uncovered(self):
        reference = np.array([[0, 5], [5, 6]])
        other = (np.array([[0, 1], [1, 5]]), np.array([[0.2, 0.6, 0.2], [0.9, 0.1, 0.0]]))
        grid = (reference, np.zeros((2, 3)))
        _, projected = blend_row("🙂Київ ", reference, [grid, other], [0.0, 1.0])
        np.testing.assert_allclose(projected, [[0.9, 0.1, 0.0], [1.0, 0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
