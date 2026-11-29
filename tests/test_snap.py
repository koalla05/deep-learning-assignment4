"""Boundary repair and frozen token/BIO offset-seam checks."""

import unittest

import numpy as np

from ensembling.snap import decode_snapped, decode_spans, snap_spans
from ner.predict import decode


class SnapTests(unittest.TestCase):
    def surfaces(self, text, spans):
        return [text[a:b] for a, b in snap_spans(text, spans)]

    def test_fragment_expands_and_repeated_word_keeps_its_own_offsets(self):
        text = "Донецьк і Донецьк"
        self.assertEqual(snap_spans(text, [(12, 16)]), [(10, 17)])
        self.assertEqual(self.surfaces("Сирецького", [(0, 3)]), ["Сирецького"])

    def test_hyphen_apostrophes_and_digits(self):
        for text in ("Кам'янець-Подільський", "Кам’янець-Подільський", "Камʼянець-Подільський"):
            with self.subTest(text=text):
                self.assertEqual(self.surfaces(text, [(5, 7)]), [text])
        self.assertEqual(self.surfaces("Київ-43", [(0, 3)]), ["Київ"])
        self.assertEqual(self.surfaces("Київ43", [(0, 3)]), ["Київ43"])

    def test_comma_space_and_emoji_stop_expansion(self):
        for text in ("Київ,Львів", "Київ Львів", "Київ🙂Львів"):
            with self.subTest(text=text):
                self.assertEqual(self.surfaces(text, [(1, 3)]), ["Київ"])
                self.assertEqual(self.surfaces(text, [(6, 8)]), ["Львів"])

    def test_expanded_overlaps_and_touching_spans_merge(self):
        self.assertEqual(self.surfaces("Донецьк", [(0, 2), (4, 7)]), ["Донецьк"])
        self.assertEqual(self.surfaces("Київ,Львів", [(0, 5), (5, 10)]), ["Київ,Львів"])

    def test_whole_entity_unchanged_and_decoder_edges_stripped(self):
        self.assertEqual(self.surfaces("у Протасовому Яру", [(2, 17)]), ["Протасовому Яру"])
        self.assertEqual(self.surfaces("«Київ»", [(0, 6)]), ["Київ"])

    def test_discarded_punctuation_does_not_create_new_entity(self):
        offsets = np.array([[0, 10], [10, 11]])
        probs = np.array([[1., 0., 0.], [0.1, 0.8, 0.1]])
        self.assertEqual(decode_snapped("тролейбуси.", offsets, probs), [])

    def test_i_after_o_starts_span_and_b_inside_word_does_not_split(self):
        text = "у Донецьк"
        offsets = np.array([[0, 1], [2, 4], [4, 9]])
        probs = np.array([[1., 0., 0.], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1]])
        self.assertEqual(decode_spans(text, offsets, probs), [(2, 9)])
        self.assertEqual(decode_snapped(text, offsets, probs), decode(text, offsets, probs))
        probs[1] = [1., 0., 0.]
        probs[2] = [0.1, 0.1, 0.8]
        self.assertEqual(decode_spans(text, offsets, probs), [(4, 9)])
        self.assertEqual(decode_snapped(text, offsets, probs), ["Донецьк"])
        self.assertEqual(decode_spans("", np.empty((0, 2)), np.empty((0, 3))), [])


if __name__ == "__main__":
    unittest.main()
